"""
Builds `tests/test_durations.json` from the per-shard files that `pytest --store-durations`
writes in the `MLflow tests` workflow (uploaded as `durations-*` artifacts).

    gh run download <run-id> --pattern 'durations-*' --dir /tmp/durations
    python dev/update_test_durations.py /tmp/durations

Tests at or above `--min-seconds` keep their own duration. The rest share their file's mean,
which keeps the output small while preserving each file's total weight.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "tests" / "test_durations.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path, help="Directory searched for *.json files")
    parser.add_argument("--min-seconds", type=float, default=1.0)
    args = parser.parse_args()

    durations: dict[str, float] = {}
    for path in sorted(args.input_dir.rglob("*.json")):
        for nodeid, seconds in json.loads(path.read_text()).items():
            # A test that runs in more than one job keeps its slowest observation.
            durations[nodeid] = max(seconds, durations.get(nodeid, 0.0))
    if not durations:
        raise SystemExit(f"No durations found under {args.input_dir}")

    tests: dict[str, float] = {}
    small_by_file: defaultdict[str, list[float]] = defaultdict(list)
    for nodeid, seconds in durations.items():
        if seconds >= args.min_seconds:
            tests[nodeid] = round(seconds, 1)
        else:
            small_by_file[nodeid.split("::", 1)[0]].append(seconds)

    files = {path: round(statistics.fmean(v), 3) for path, v in small_by_file.items()}
    small = [s for v in small_by_file.values() for s in v]
    output = {
        "default": round(statistics.fmean(small), 3) if small else 0.0,
        "files": dict(sorted(files.items())),
        "tests": dict(sorted(tests.items())),
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=1) + "\n")
    print(
        f"Wrote {OUTPUT_PATH} ({len(tests)} tests >= {args.min_seconds}s, "
        f"{len(files)} files, {len(durations)} tests total)"
    )


if __name__ == "__main__":
    main()
