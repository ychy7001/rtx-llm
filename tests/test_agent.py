import json
import time
import unittest

from benchmarks import agent

ARGS = {"query": "synthetic"}
CALL = {"name": "search", "arguments": ARGS}
EXPECTED = {"text": "", "calls": [CALL]}


def message(text):
    return {"type": "message", "content": [{"type": "output_text", "text": text}]}


def terminal(outputs):
    return {
        "type": "response.completed",
        "response": {
            "status": "completed",
            "output": outputs,
            "usage": {"input_tokens": 100, "output_tokens": 20},
        },
    }


def call():
    return {"type": "function_call", "name": "search", "arguments": json.dumps(ARGS)}


def delta(i=0):
    return {
        "type": "response.function_call_arguments.delta",
        "output_index": i,
        "delta": json.dumps(ARGS),
    }


def run(events, expected=EXPECTED):
    return agent.score(events, expected, time.monotonic())


class AgentTests(unittest.TestCase):
    def test_profiles(self):
        request = dict(
            stream=True,
            store=False,
            input=[],
            tool_choice="auto",
            parallel_tool_calls=True,
            tools=[dict(type="function", name="search")],
            chat_template_kwargs={"enable_thinking": False},
        )
        raw = json.dumps(request)
        self.assertEqual(agent.prepare(raw, "default", 1), request)
        for arm in agent.SAMPLING:
            got = agent.prepare(raw, arm, 1)
            self.assertEqual(got["tools"], request["tools"])
            self.assertEqual(
                got["chat_template_kwargs"]["enable_thinking"],
                arm in {"low", "high", "xhigh"},
            )
        with self.assertRaises(ValueError):
            agent.prepare(raw, "low", 22)
        with self.assertRaises(ValueError):
            agent.prepare(json.dumps(dict(request, store=True)), "low", 1)

    def test_tool_and_hidden(self):
        output = [{"type": "reasoning", "summary": "not-for-report"}, call()]
        row = run([delta(1), terminal(output)])
        self.assertTrue(row["ok"])
        self.assertNotIn("not-for-report", json.dumps(row))
        self.assertNotIn("synthetic", json.dumps(row))
        self.assertFalse(run([terminal(output)])["stream_equal"])

    def test_public(self):
        text = {"type": "response.output_text.delta", "delta": "ABC"}
        for outputs, i, position in [
            ([message("ABC"), call()], 1, "before"),
            ([call(), message("ABC")], 0, "after"),
        ]:
            row = run([text, delta(i), terminal(outputs)])
            self.assertFalse(row["ok"])
            self.assertEqual(row[position], 3)
            self.assertEqual(row["latin"], 3)
        row = run(
            [dict(text, delta="2"), terminal([message("2")])], dict(text="2", calls=[])
        )
        self.assertTrue(row["ok"])

    def test_untrusted_usage(self):
        done = terminal([call()])
        done["response"]["usage"]["output_tokens"] = "not-for-report"
        with self.assertRaisesRegex(ValueError, "invalid usage counters"):
            run([delta(), done])

    def test_multiple(self):
        stream = [delta(), delta(1), terminal([call(), call()])]
        self.assertTrue(run(stream)["excess"])
        self.assertFalse(run(stream)["ok"])
        self.assertTrue(run(stream, dict(text="", calls=[CALL, CALL]))["ok"])

    def test_stream(self):
        events = [delta(), terminal([call()])]
        lines = [
            part
            for event in events
            for part in [b"data: " + json.dumps(event).encode() + b"\n", b"\n"]
        ]
        self.assertTrue(run(agent.events(lines))["ok"])
        for broken in [
            [],
            events * 2,
            [{"type": "response.failed"}],
            agent.events(lines[:-1]),
        ]:
            with self.assertRaises(ValueError):
                run(broken)
