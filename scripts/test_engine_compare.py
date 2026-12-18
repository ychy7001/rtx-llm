import argparse
import copy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest

import engine_compare as bench


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/forbidden":
            self.server.redirected = True
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["content-length"]))
        body = json.loads(raw)
        if body["model"] == "redirect":
            self.send_response(302)
            self.send_header("Location", "/forbidden")
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()

        def event(d):
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")

        self.wfile.write(b": keep-alive\n\n")
        event({"choices": [{"delta": {"role": "assistant"}}]})
        time.sleep(.01)
        event({"choices": [{"delta": {"reasoning": "synthetic-only"}}]})
        if body["model"] == "interrupt":
            return
        event({"choices": [{"delta": {"content": "synthetic-only"}, "finish_reason": "length"}]})
        kind = body["model"]
        if kind != "missing":
            event({"usage": {"prompt_tokens": 25, "completion_tokens": 0 if kind == "zero" else 2}})
        if kind == "conflict":
            event({"usage": {"prompt_tokens": 0, "completion_tokens": 0}})
        self.wfile.write(b"data: [DONE]\n\n")


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        cls.server.redirected = False
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = "http://127.0.0.1:" + str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_loopback_and_grid(self):
        self.assertEqual(bench.port_of(self.url), self.server.server_port)
        for url in ("https://127.0.0.1:80", "http://localhost:80", self.url + "@other",
                    self.url + "/path", "http://10.0.0.1:8080", "http://127.0.0.1:65536"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.port_of(url)
        for grid in ("0:0", "1:33", "1:2,2", "-1:4", "65537:2"):
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.grid_of(grid)

    def read(self, mode):
        return bench.request(self.server.server_port, mode, "test-only", {"timeout_s": 5, "body": {"max_tokens": 8}})

    def test_sse_and_no_redirects(self):
        good = self.read("ok")
        self.assertEqual(good["status"], "ok")
        self.assertGreaterEqual(good["ttft_ms"], 8)
        self.assertGreater(good["tpot_ms"], 0)
        self.assertNotIn("synthetic-only", json.dumps(good))
        for key, status in (("interrupt", "incomplete"), ("missing", "missing_usage"),
                            ("zero", "zero_usage"), ("redirect", "http_error"), ("conflict", "usage_conflict")):
            result = self.read(key)
            self.assertEqual(result["status"], status)
            self.assertIsNone(bench.stats([result], 1)["output_tps"])
        self.assertFalse(self.server.redirected)
        self.assertEqual(result["usage"], [25, 2])
        self.assertEqual(result["conflicting_usage"], [0, 0])

    def test_counters_and_gauges(self):
        def metrics(hits, queries, label="a"):
            return bench.parse_metrics(
                'vllm:prefix_cache_queries_total{model_name="m",engine="a"} ' + str(queries) + "\n"
                'vllm:prefix_cache_hits_total{model_name="m",engine="' + label + '"} ' + str(hits) + "\n"
                'vllm:num_requests_running{model_name="m"} 0\n'
                'vllm:num_requests_running{model_name="other"} 7\n'
                'vllm:kv_cache_usage_perc{model_name="m"} NaN\n', "m")
        a, b = metrics(1, 3), metrics(3, 7)
        obs = bench.summarize_metrics([a, b])
        self.assertEqual(obs["prefix_hit_ratio"], {"quality": "observed", "value": .5})
        self.assertEqual(obs["num_requests_running"]["value"], 0)
        self.assertEqual(obs["kv_cache_usage_perc"]["quality"], "invalid")
        self.assertEqual(bench.summarize_metrics([a, a])["prefix_hit_ratio"]["quality"], "no_queries")
        self.assertEqual(bench.summarize_metrics([b, a])["prefix_cache_hits_total"]["quality"], "counter_reset")
        self.assertEqual(bench.summarize_metrics([a, {}])["prefix_cache_hits_total"]["quality"], "missing")
        self.assertEqual(bench.summarize_metrics([a, metrics(3, 7, "b")])["prefix_cache_hits_total"]["quality"], "label_change")
        self.assertEqual(bench.summarize_metrics([a, metrics(8, 9)])["prefix_hit_ratio"]["quality"], "conflict")
        duplicate = bench.parse_metrics("vllm:num_requests_running 1\nvllm:num_requests_running 2", "m")
        self.assertEqual(duplicate["num_requests_running"][0], "ambiguous")

    def test_cli_comparison(self):
        with TemporaryDirectory() as tmp:
            def run(name, code=0):
                dest = Path(tmp) / (name + ".json")
                self.assertEqual(bench.main([self.url, name, str(dest), "--grid", "0:1,2;1024:1",
                                             "--rounds", "1", "--no-thinking", "--label", name]), code)
                return json.loads(dest.read_text())
            old, new = run("old"), run("new")
            comparison = bench.compare(old, new)
            self.assertTrue(all(c["all_complete"] for c in comparison["cells"]))
            self.assertTrue(all(c["reported_token_totals_equal"] for c in comparison["cells"]))
            self.assertEqual(old["cells"][0]["metrics"]["prefix_hit_ratio"]["quality"], "unavailable")
            self.assertEqual(len({r["prompt_sha256"] for cell in old["cells"] for r in cell["requests"]}), 4)
            self.assertEqual(bench.main(["compare", tmp+"/old.json", tmp+"/new.json", tmp+"/diff.json"]), 0)
            partial = run("missing", 2)
            self.assertIsNone(bench.compare(old, partial)["cells"][0]["delta_percent"]["total_tps"])
            drift = copy.deepcopy(new)
            drift["cells"][0]["requests"][0]["prompt_sha256"] = "changed"
            with self.assertRaises(ValueError):
                bench.compare(old, drift)
            new["options"]["seed"] = 33
            with self.assertRaises(ValueError):
                bench.compare(old, new)

    def test_warmup_excluded_and_one_token_has_no_tpot(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "result.json"
            cmd = [self.url, "ok", str(dest), "--warmup", "--rounds", "1", "--grid", "0:1"]
            self.assertEqual(bench.main(cmd), 0)
            run = json.loads(dest.read_bytes())
            self.assertEqual(run["warmup"]["status"], "ok")
            self.assertEqual(run["cells"][0]["summary"]["completed"], 1)
            cmd[1:3] = ["interrupt", str(Path(tmp) / "failed.json")]
            self.assertEqual(bench.main(cmd), 2)
            self.assertFalse(json.loads(Path(cmd[2]).read_bytes())["cells"])
        single = {"usage": [3, 1], "ttft_ms": 100, "tpot_ms": None, "wall_ms": 130, "status": "ok"}
        summary = bench.stats([single], .2)
        self.assertIsNone(summary["tpot_ms_p95"])
        self.assertEqual(summary["total_tps"], 20)


if __name__ == "__main__":
    unittest.main()
