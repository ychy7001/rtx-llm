#!/usr/bin/env python3
"""Repeatable loopback-only comparison of two separately started OpenAI-compatible engines."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time

SCHEMA = "ails.engine-bench.v1"
CORPUS = Path(__file__).resolve().parents[1] / "data/real_prompts.jsonl"
FILL = " Read the same source document and use its facts to answer the final question."
COUNTERS = ("prefix_cache_hits_total", "prefix_cache_queries_total", "num_preemptions_total",
            "prompt_tokens_total", "generation_tokens_total")
GAUGES = ("kv_cache_usage_perc", "num_requests_running", "num_requests_waiting")


def port_of(url):
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/?", url)
    if not match or int(match[1]) > 65535:
        raise argparse.ArgumentTypeError("expected http://127.0.0.1:PORT")
    return int(match[1])


def lab_headers(path):
    """Accept only a private, bounded lab token. Keep it out of benchmark metadata."""
    if path is None:
        return {}
    try:
        # Validate the open descriptor, not a possibly replaced directory entry.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
                    or info.st_uid != os.geteuid() or not 16 <= info.st_size <= 257):
                raise ValueError()
            token = os.read(fd, 258)
            if len(token) != info.st_size or not re.fullmatch(rb"[A-Za-z0-9._~-]{16,256}\n?", token):
                raise ValueError()
        finally:
            os.close(fd)
    except (OSError, ValueError):
        raise ValueError("invalid --key-file: expected an owned 0600 regular file with a lab token") from None
    return {"Authorization": "Bearer " + token.decode("ascii").removesuffix("\n")}


def grid_of(text):
    cells = []
    for group in text.split(";"):
        if not re.fullmatch(r"\d{1,6}:\d{1,2}(,\d{1,2})*", group):
            raise argparse.ArgumentTypeError("expected 0:1,2;1024:1,2")
        size, levels = group.split(":")
        for c in map(int, levels.split(",")):
            cell = (int(size), c)
            if not 1 <= c <= 32 or int(size) > 65536 or cell in cells:
                raise argparse.ArgumentTypeError("duplicate or out-of-range grid cell")
            cells.append(cell)
    return cells


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prompt(corpus, size, concurrency, i, seed, shared):
    # Common source text, fixed identity and no dependence on thread ordering or model ID.
    key = digest([seed, size, concurrency, i])
    prefix = digest([seed, size, concurrency]) if shared else key
    source = (FILL.split() * (size // len(FILL.split()) + 1))[:size]
    task = corpus[int(key[:8], 16) % len(corpus)]
    return f"[{prefix[:16]}]\n" + " ".join(source) + f"\n[{key[16:32]}] {task}"


def request(port, model, text, options, headers=None):
    payload = {"model": model, "messages": [{"role": "user", "content": text}], **options["body"]}
    body = json.dumps(payload).encode()
    start = time.monotonic()
    result = {"prompt_sha256": digest(text), "http": None, "ttft_ms": None,
              "tpot_ms": None, "usage": None, "finish": None, "done": False}

    def read_stream(response):
        for raw in response:
            if time.monotonic() - start > options["timeout_s"]:
                raise TimeoutError()
            if not raw.startswith(b"data:"):
                continue
            raw = raw[5:].strip()
            if raw == b"[DONE]":
                result["done"] = True
                break
            chunk = json.loads(raw)
            if not isinstance(chunk, dict) or "error" in chunk:
                return "stream_error"
            usage = chunk.get("usage")
            if usage is not None:
                pair = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")]
                if any(type(n) is not int or n < 0 for n in pair):
                    return "invalid_usage"
                if result["usage"] is not None and result["usage"] != pair:
                    result["conflicting_usage"] = pair
                    return "usage_conflict"
                result["usage"] = pair
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if result["ttft_ms"] is None and any(
                    isinstance(delta.get(k), str) and delta[k] for k in ("content", "reasoning_content", "reasoning")
                ):
                    result["ttft_ms"] = (time.monotonic() - start) * 1000
                if choice.get("finish_reason"):
                    result["finish"] = choice["finish_reason"] if choice["finish_reason"] in ("stop", "length") else "other"
        if not result["done"] or result["finish"] not in ("stop", "length"):
            return "incomplete"
        if result["ttft_ms"] is None:
            return "empty_output"
        if result["usage"] is None:
            return "missing_usage"
        if 0 in result["usage"]:
            return "zero_usage"
        if result["usage"][1] > options["body"]["max_tokens"]:
            return "invalid_usage"
        return "ok"

    try:
        # Literal loopback only. HTTPConnection neither reads proxy env nor follows redirects.
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=options["timeout_s"])) as client:
            client.request("POST", "/v1/chat/completions", body,
                           {"Content-Type": "application/json", **(headers or {})})
            with client.getresponse() as response:
                result["http"] = response.status
                result["status"] = read_stream(response) if response.status == 200 else "http_error"
    except (http.client.HTTPException, OSError, ValueError, TypeError, AttributeError) as exc:
        result["status"] = "transport_or_format_error"
        result["error_type"] = type(exc).__name__
    result["wall_ms"] = (time.monotonic() - start) * 1000
    if result["status"] == "ok" and result["usage"][1] > 1:
        result["tpot_ms"] = (result["wall_ms"] - result["ttft_ms"]) / (result["usage"][1] - 1)
    return result


def parse_metrics(text, model):
    """Single-series vLLM projection. Do not combine workers or publish labels."""
    values = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        match = re.fullmatch(r"vllm:(\w+)(\{.*\})?\s+(\S+)(?:\s+\d+)?", line)
        if not match or match[1] not in COUNTERS + GAUGES:
            continue
        name, labels, raw = match.groups()
        found = re.search(r'(?:\{|,)\s*model_name="([^"]*)"', labels or "")
        if found and found[1] != model:
            continue
        if name in values:
            values[name] = ("ambiguous", None, None)
            continue
        try:
            value = float(raw)
            valid = math.isfinite(value) and value >= 0
            valid &= value <= 1 if name == "kv_cache_usage_perc" else value.is_integer()
        except ValueError:
            valid = False
        values[name] = ("observed", value, labels) if valid else ("invalid", None, None)
    return values


def snapshot(port, model, headers=None):
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1)) as client:
            client.request("GET", "/metrics", headers=headers or {})
            with client.getresponse() as response:
                if response.status != 200:
                    return {}
                body = response.read(4 * 1024 * 1024 + 1)
                if len(body) <= 4 * 1024 * 1024:
                    return parse_metrics(body.decode(), model)
    except (http.client.HTTPException, OSError, ValueError):
        pass
    return {}


def summarize_metrics(frames):
    summary = {}
    for key in COUNTERS + GAUGES:
        series = [f.get(key, ("missing", None, None)) for f in frames]
        quality = next((s[0] for s in series if s[0] != "observed"), "observed")
        value = None
        if quality == "observed":
            samples = [s[1] for s in series]
            if len({s[2] for s in series}) != 1:
                quality = "label_change"
            elif key in GAUGES:
                value = max(samples)
            elif any(a > b for a, b in zip(samples, samples[1:])):
                quality = "counter_reset"
            else:
                value = samples[-1] - samples[0]
        summary[key] = {"quality": quality, "value": value}
    hits, queries = (summary[k]["value"] for k in COUNTERS[:2])
    ratio, quality = None, "unavailable"
    if hits is not None and queries is not None:
        if hits > queries or frames[0][COUNTERS[0]][2] != frames[0][COUNTERS[1]][2]:
            quality = "conflict"
        elif queries == 0:
            quality = "no_queries"
        else:
            ratio, quality = hits / queries, "observed"
    summary["prefix_hit_ratio"] = {"quality": quality, "value": ratio}
    return summary


def stats(rows, wall):
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {"completed": len(ok), "statuses": dict(Counter(r["status"] for r in rows)),
               "wall_s": wall}
    for name in ("ttft_ms", "tpot_ms", "wall_ms"):
        vals = sorted(r[name] for r in ok if r[name] is not None)
        summary[name + "_samples"] = len(vals)
        for pct in (50, 95, 99):
            summary[f"{name}_p{pct}"] = vals[math.ceil(len(vals) * pct / 100) - 1] if vals else None
    for name, index in (("input", 0), ("output", 1)):
        summary[name+"_tokens"] = sum(r["usage"][index] for r in ok) if ok else None
    summary["output_tps"] = summary["output_tokens"] / wall if ok else None
    summary["total_tps"] = (summary["input_tokens"] + summary["output_tokens"]) / wall if ok else None
    summary["completed_rps"] = len(ok) / wall
    return summary


def measure(port, model, options, concurrency, prompts, headers=None):
    frames = [snapshot(port, model, headers)]
    stop = threading.Event()

    def observe():
        while not stop.wait(.25):
            frames.append(snapshot(port, model, headers))

    watcher = threading.Thread(target=observe)
    watcher.start()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            start = time.monotonic()
            rows = list(pool.map(lambda p: request(port, model, p, options, headers), prompts))
            wall = time.monotonic() - start
    finally:
        stop.set()
        watcher.join()
    frames.append(snapshot(port, model, headers))
    return {"summary": stats(rows, wall), "metrics": summarize_metrics(frames),
            "scrapes": len(frames), "requests": rows}


def benchmark(args, headers=None):
    corpus = [json.loads(line)["prompt"] for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    body = {"stream": True, "stream_options": {"include_usage": True},
            "temperature": 0, "max_tokens": args.max_tokens}
    if args.no_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if args.ignore_eos:
        body["ignore_eos"] = True
    options = {"body": body, "grid": args.grid, "rounds": args.rounds, "seed": args.seed,
               "shared": args.shared, "timeout_s": args.timeout, "corpus_sha256": digest(corpus),
               "warmup": args.warmup}
    result = {"schema": SCHEMA, "label": args.label, "model": args.model, "options": options, "cells": []}
    if args.warmup:
        warmup = request(args.port, args.model, "Warm up: count from 1 to 100.", options, headers)
        result["warmup"] = warmup
        if warmup["status"] != "ok":
            print("warmup failed:", warmup["status"], file=sys.stderr)
            return result
    for size, c in args.grid:
        prompts = [prompt(corpus, size, c, i, args.seed, args.shared) for i in range(c * args.rounds)]
        cell = measure(args.port, args.model, options, c, prompts, headers)
        cell.update({"context_words": size, "concurrency": c})
        result["cells"].append(cell)
        print(f"{args.label}: words={size} c={c} statuses={cell['summary']['statuses']}", flush=True)
    return result


def compare(old, new):
    if old.get("schema") != SCHEMA or new.get("schema") != SCHEMA or old["options"] != new["options"]:
        raise ValueError("different schema, inputs or measurement options")
    opts = old["options"]
    if len(old["cells"]) != len(new["cells"]) or len(old["cells"]) != len(opts["grid"]):
        raise ValueError("incomplete grid")
    report = []
    for a, b, (n, c) in zip(old["cells"], new["cells"], opts["grid"]):
        for cell in (a, b):
            if (cell["context_words"], cell["concurrency"]) != (n, c) or len(cell["requests"]) != c * opts["rounds"]:
                raise ValueError("incomplete cell")
        if [r["prompt_sha256"] for r in a["requests"]] != [r["prompt_sha256"] for r in b["requests"]]:
            raise ValueError("different prompts")
        left, right = (stats(x["requests"], x["summary"]["wall_s"]) for x in (a, b))
        valid = left["completed"] == right["completed"] == c * opts["rounds"]
        pct = {}
        for key in ("ttft_ms_p95", "tpot_ms_p95", "output_tps", "total_tps"):
            pct[key] = (right[key] / left[key] - 1) * 100 if valid and left[key] and right[key] is not None else None
        report.append({"context_words": n, "concurrency": c, "all_complete": valid,
                       "reported_token_totals_equal": all(left[k] == right[k] for k in ("input_tokens", "output_tokens")) if valid else None,
                       "old": left, "new": right, "delta_percent": pct})
    return {"schema": "ails.engine-compare.v1", "labels": [old["label"], new["label"]],
            "models": [old["model"], new["model"]], "options": opts, "cells": report}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    if argv[:1] == ["compare"]:
        parser.add_argument("old", type=Path)
        parser.add_argument("new", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args(argv[1:])
        result = compare(json.loads(args.old.read_bytes()), json.loads(args.new.read_bytes()))
        complete = all(c["all_complete"] for c in result["cells"])
    else:
        parser.add_argument("port", metavar="url", type=port_of)
        parser.add_argument("model")
        parser.add_argument("output", type=Path)
        parser.add_argument("--label", default="trial")
        parser.add_argument("--grid", type=grid_of, default="0:1,2,4;1024:1,2")
        parser.add_argument("--rounds", type=int, default=2)
        parser.add_argument("--max-tokens", type=int, default=32)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--timeout", type=int, default=90)
        parser.add_argument("--no-thinking", action="store_true")
        parser.add_argument("--ignore-eos", action="store_true")
        parser.add_argument("--shared", action="store_true")
        parser.add_argument("--warmup", action="store_true")
        parser.add_argument("--key-file", metavar="FILE",
                            help="optional owned 0600 lab token for loopback chat and metrics (16-256 ASCII characters)")
        args = parser.parse_args(argv)
        if not (1 <= args.rounds <= 50 and 1 <= args.max_tokens <= 4096 and 1 <= args.timeout <= 600):
            parser.error("invalid rounds [1,50], max_tokens [1,4096] or timeout [1,600]")
        if sum(c * args.rounds for _, c in args.grid) > 4096 or any(
            size * c * args.rounds > 8_000_000 for size, c in args.grid
        ):
            parser.error("reduce --grid or --rounds: 4096 requests/run, 8M fill words/cell maximum")
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", args.label):
            parser.error("use a public label")
        if args.output.exists():
            parser.error("output exists; choose a fresh file")
        try:
            headers = lab_headers(args.key_file)
        except ValueError as exc:
            parser.error(str(exc))
        result = benchmark(args, headers)
        complete = bool(result["cells"]) and all(c["summary"]["completed"] == len(c["requests"]) for c in result["cells"])
    with args.output.open("x", encoding="utf-8") as fh:
        json.dump(result, fh, allow_nan=False, ensure_ascii=False, indent=2)
        fh.write("\n")
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
