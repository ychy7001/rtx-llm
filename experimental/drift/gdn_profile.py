"""Extract a static six-kernel experiment profile, never a production default."""

import argparse
import json
from pathlib import Path

if __package__:
    from .gdn_lab import KERNELS
else:
    from gdn_lab import KERNELS


def profile(events):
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
    args = parser.parse_args()
    with args.events.open() as stream:
        pins = profile(json.loads(line) for line in stream)
    print(json.dumps(pins, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
