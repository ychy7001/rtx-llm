"""Replay one external synthetic native Responses request on an isolated local engine."""

import argparse
from collections import Counter
import hashlib
import http.client
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from engine_compare import port_of, lab_headers  # noqa: E402

THINK = dict(
    temperature=1.0,
    top_p=0.95,
    top_k=20,
    min_p=0.0,
    presence_penalty=0.0,
    repetition_penalty=1.0,
)
SAMPLING = {
    "default": {},
    "off": dict(THINK, temperature=0.7, top_p=0.8, presence_penalty=1.5),
    "greedy": {"temperature": 0},
    "low": THINK,
    "high": THINK,
    "xhigh": THINK,
}


def prepare(raw, arm, tool_count):
    body = json.loads(raw)
    if (
        not isinstance(body, dict)
        or body.get("stream") is not True
        or body.get("store") is not False
        or body.get("chat_template_kwargs") != {"enable_thinking": False}
        or body.get("tool_choice") != "auto"
        or body.get("parallel_tool_calls") is not True
        or not isinstance(body.get("input"), list)
        or not isinstance(body.get("tools"), list)
        or len(body["tools"]) != tool_count
        or tool_count < 1
        or any(t["type"] != "function" for t in body["tools"])
        or len({t["name"] for t in body["tools"]}) != tool_count
        or body.keys()
        & (
            THINK.keys()
            | {
                "seed",
                "reasoning",
                "reasoning_effort",
                "enable_thinking",
                "previous_response_id",
                "conversation",
                "background",
            }
        )
    ):
        raise ValueError("expected an unmodified, stateless, synthetic native request")
    body.update(SAMPLING[arm])
    if arm in {"low", "high", "xhigh"}:
        body["chat_template_kwargs"] = dict(enable_thinking=True, reasoning_effort=arm)
    return body


def events(lines):
    data = []
    for line in lines:
        if line.startswith(b"data:"):
            data.append(line[5:].strip())
        elif not line.strip() and data:
            payload = b"\n".join(data)
            data.clear()
            if payload == b"[DONE]":
                return
            yield json.loads(payload)
    if data:
        raise ValueError("truncated event")


def score(stream, expected, start):
    terminal = None
    text, args = [], {}
    first_public = None
    for event in stream:
        kind = event["type"]
        if terminal is not None or kind in {
            "error",
            "response.failed",
            "response.incomplete",
        }:
            raise ValueError("invalid terminal event")
        if kind == "response.output_text.delta":
            text.append(event["delta"])
        elif kind == "response.function_call_arguments.delta":
            args.setdefault(event["output_index"], []).append(event["delta"])
        elif kind == "response.completed":
            terminal = event["response"]
        if first_public is None and (
            text
            or args
            or (
                kind == "response.output_item.added"
                and event["item"]["type"] == "function_call"
            )
        ):
            first_public = round(1000 * (time.monotonic() - start))
    if not terminal or terminal["status"] != "completed":
        raise ValueError("missing completion")
    calls, parts = {}, []
    before = after = 0
    for idx, item in enumerate(terminal["output"]):
        if item["type"] == "function_call":
            calls[idx] = item
        elif item["type"] == "message":
            for part in item["content"]:
                if part["type"] != "output_text":
                    raise ValueError("unexpected public item")
                part_text = part["text"]
                parts.append(part_text)
                if calls:
                    after += len(part_text)
                else:
                    before += len(part_text)
        elif item["type"] != "reasoning":
            raise ValueError("unexpected item")
    public = "".join(parts)
    equal = "".join(text) == public and {i: "".join(v) for i, v in args.items()} == {
        i: c["arguments"] for i, c in calls.items()
    }
    wanted = expected["calls"]
    names = [c["name"] for c in calls.values()]
    names_ok = names == [c["name"] for c in wanted]
    try:
        arguments = [json.loads(c["arguments"]) for c in calls.values()]
        args_ok = json.dumps(arguments, sort_keys=True) == json.dumps(
            [c["arguments"] for c in wanted], sort_keys=True
        )
    except ValueError:
        args_ok = False
    exact = public.strip() == expected["text"]
    usage = terminal["usage"]
    if not all(
        type(usage[k]) is int and usage[k] >= 0
        for k in ("input_tokens", "output_tokens")
    ):
        raise ValueError("invalid usage counters")
    return dict(
        completed=True,
        stream_equal=equal,
        calls=len(calls),
        excess=len(calls) > len(wanted),
        names_ok=names_ok,
        args_ok=args_ok,
        exact=exact,
        chars=len(public),
        before=before if calls else 0,
        after=after,
        latin=sum(ch.isascii() and ch.isalpha() for ch in public),
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        first_public_ms=first_public,
        elapsed_ms=round(1000 * (time.monotonic() - start)),
        ok=equal and names_ok and args_ok and exact,
    )


def run(port, headers, body, expected):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    start = time.monotonic()
    try:
        conn.request(
            "POST",
            "/v1/responses",
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                **headers,
            },
        )
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError("bad response status")
            return score(events(response), expected, start)
    except (
        http.client.HTTPException,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        return dict(completed=False, ok=False, error=type(exc).__name__)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("expected", type=Path)
    parser.add_argument("--tool-count", type=int, required=True)
    parser.add_argument("--arm", choices=SAMPLING, required=True)
    parser.add_argument("--port-url", type=port_of, help="omit for offline validation")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument(
        "--repeat", type=int, choices=range(1, 101), default=1, metavar="N"
    )
    args = parser.parse_args()
    try:
        raw = args.request.read_bytes()
        body = prepare(raw, args.arm, args.tool_count)
        expected = json.loads(args.expected.read_bytes())
        names = {t["name"] for t in body["tools"]}
        if (
            set(expected) != {"text", "calls"}
            or not isinstance(expected["text"], str)
            or not isinstance(expected["calls"], list)
            or any(
                set(c) != {"name", "arguments"}
                or c["name"] not in names
                or not isinstance(c["arguments"], dict)
                for c in expected["calls"]
            )
        ):
            raise ValueError()
        if not expected["calls"] and not expected["text"].strip():
            raise ValueError()
        headers = lab_headers(args.key_file)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        parser.error("invalid synthetic request, expected result, or lab key")
    print(
        json.dumps(
            dict(
                sha256=hashlib.sha256(raw).hexdigest(),
                arm=args.arm,
                tools=len(body["tools"]),
                offline=args.port_url is None,
            )
        ),
        flush=True,
    )
    if args.port_url is None:
        return 0
    counts = Counter()
    for seed in range(1, args.repeat + 1):
        row = run(args.port_url, headers, dict(body, seed=seed), expected)
        print(json.dumps(dict(seed=seed, **row)), flush=True)
        counts["completed"] += row["completed"]
        counts["ok"] += row["ok"]
        if not row["completed"]:
            break
    print(json.dumps(dict(planned=args.repeat, **counts)))
    return int(counts["ok"] != args.repeat)


if __name__ == "__main__":
    raise SystemExit(main())
