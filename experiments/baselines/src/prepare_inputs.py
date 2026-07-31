from __future__ import annotations

import argparse
import json

from .inputs import prepare_inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--output", default="artifacts/inputs_lock.json")
    args = parser.parse_args()
    lock = prepare_inputs(args.config, args.output)
    print(json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
