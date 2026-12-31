"""Extract a static six-kernel experiment profile, never a production default."""

import argparse
import json
from pathlib import Path

if __package__:
    from .gdn_lab import KERNELS
else:
    from gdn_lab import KERNELS


def profile(events, *, keyed=False):
    pins = {}
    for row in events:
        if row["kind"] != "choice":
            continue
        name = row["op"]
        if name not in KERNELS:
            raise ValueError("unknown kernel")
        conf = {k: row[k] for k in ("tiles", "warps", "stages")}
        tiles = conf["tiles"]
        if not isinstance(tiles, dict) or set(tiles) - {"BK", "BV"}:
            raise ValueError("unexpected tile parameters")
        if any(
            type(v) is not int or v <= 0
            for v in (conf["warps"], conf["stages"], *tiles.values())
        ):
            raise ValueError("invalid kernel parameter")
        if keyed:
            key = row["key"]
            if (
                not isinstance(key, str)
                or len(key) != 64
                or set(key) - set("0123456789abcdef")
            ):
                raise ValueError("missing or malformed tuning key")
            group = pins.setdefault(name, {})
            if key in group and group[key] != conf:
                raise ValueError("conflicting choices for one tuning key")
            group[key] = conf
            continue
        if name in pins and pins[name] != conf:
            raise ValueError(
                f"{name}: distinct choices, cannot replay as one static configuration"
            )
        pins[name] = conf
    if pins.keys() != KERNELS.keys():
        raise ValueError("incomplete GDN observation")
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument(
        "--keyed", action="store_true", help="retain every Triton key for replay"
    )
    args = parser.parse_args()
    with args.events.open() as stream:
        pins = profile((json.loads(line) for line in stream), keyed=args.keyed)
    print(json.dumps(pins, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
