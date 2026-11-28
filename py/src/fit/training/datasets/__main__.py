"""CLI entry point: python -m fit.training.datasets {list,load}."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import list_datasets, load_dataset


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fit.training.datasets",
        description="Dataset ingestion CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available datasets")

    load_p = sub.add_parser("load", help="Load a dataset into JSONL")
    load_p.add_argument("name", help="Dataset name")
    load_p.add_argument(
        "--output", "-o",
        default="-",
        help="Output file (default: stdout)",
    )
    load_p.add_argument(
        "--cache-dir",
        default="~/.cache/fit/datasets",
        help="HuggingFace cache directory",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.command == "list":
        for name in sorted(list_datasets()):
            print(name)
        return

    records = load_dataset(args.name, cache_dir=args.cache_dir)

    out = sys.stdout if args.output == "-" else open(args.output, "w")  # noqa: SIM115
    try:
        for rec in records:
            out.write(json.dumps(asdict(rec)) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()

    if args.output != "-":
        print(
            f"Wrote {len(records)} records to {args.output}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
