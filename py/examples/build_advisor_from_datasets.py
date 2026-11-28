"""Build a library advisor from all available public datasets."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

# Add src to path for direct execution
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fit.training.datasets import list_datasets, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load all datasets, merge records, build unified advisor",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./combined-advisor.yaml",
        help="Output path for advisor library (default: ./combined-advisor.yaml)",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="~/.cache/fit/datasets",
        help="HuggingFace dataset cache directory",
    )
    parser.add_argument(
        "--min-variants",
        type=int,
        default=1,
        help="Minimum variants for library entries (default: 1)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # -- Step 1: Load all datasets --
    all_records = []
    per_dataset: dict[str, int] = {}

    for name in list_datasets():
        try:
            records = load_dataset(name, cache_dir=args.cache_dir)
            per_dataset[name] = len(records)
            all_records.extend(records)
            print(f"  [ok] {name}: {len(records)} records")
        except ImportError as exc:
            print(f"  [skip] {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [err] {name}: {exc}")

    print(f"\nLoaded {len(all_records)} records from {len(per_dataset)} datasets")

    if not all_records:
        print("No records loaded — nothing to build. Exiting.")
        sys.exit(1)

    # -- Step 2: Record stats --
    domains = Counter(r.advice_domain for r in all_records)
    scores = [r.reward_score for r in all_records if r.reward_score is not None]

    print(f"\nDomains: {dict(domains)}")
    if scores:
        avg = sum(scores) / len(scores)
        lo, hi = min(scores), max(scores)
        print(f"Scores:  n={len(scores)}  avg={avg:.3f}  min={lo:.3f}  max={hi:.3f}")

    # -- Step 3: Build library --
    try:
        from fit.training.library_advisor import build_library_from_sessions
    except ImportError:
        print(
            "\nlibrary_advisor not available yet — skipping library build."
            "\nRecords loaded successfully; re-run once library_advisor lands."
        )
        sys.exit(0)

    library = build_library_from_sessions(
        all_records, min_variants=args.min_variants,
    )

    # -- Step 4: Save --
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    library.save(str(output))
    print(f"\nLibrary saved to {output}")

    # -- Step 5: Summary --
    entries = library.entries if hasattr(library, "entries") else []
    print(f"Library size: {len(entries)} entries")

    if entries:
        ranked = sorted(entries, key=lambda e: e.score, reverse=True)
        print("\nTop 10 entries by score:")
        for i, entry in enumerate(ranked[:10], 1):
            print(f"  {i:2d}. [{entry.score:.3f}] {entry.intent[:72]}")

        covered_domains = {e.domain for e in entries if hasattr(e, "domain")}
        print(f"\nCoverage: {len(covered_domains)} domains, {len(entries)} entries")


if __name__ == "__main__":
    main()
