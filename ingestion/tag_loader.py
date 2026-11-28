"""
ingestion/tag_loader.py

Loads pi_tags.csv and historian_samples.csv, joins them on tag_name,
and returns a list of dicts — one per tag — with all fields from both files.

Validation on load:
  - Every tag in pi_tags.csv MUST have a row in historian_samples.csv.
    Missing telemetry stats would silently skip the check_telemetry_quality
    MCP tool in Node 2 — that is a silent correctness failure, not just a
    data gap. We raise explicitly rather than skipping.

Usage:
    from ingestion.tag_loader import load_tags

    tags = load_tags()
    # tags[0] → {
    #     "tag_name":  "101_TI_401A.PV",
    #     "variable":  "temperature",
    #     "unit":      "degC",
    #     "equipment_hint": "E-101A",
    #     "train":     "A",
    #     "mean":      185.4,
    #     "std":       12.3,
    #     "min":       120.0,
    #     "max":       245.0,
    # }
"""

import pandas as pd
from pathlib import Path


def load_tags(
        tags_path: str = "data/pi_tags.csv",
        telemetry_path: str = "data/historian_samples.csv",
) -> list[dict]:
    """
    Load and join PI tags with historian telemetry statistics.

    Args:
        tags_path:      Path to pi_tags.csv
        telemetry_path: Path to historian_samples.csv

    Returns:
        List of dicts, one per tag, with keys:
        tag_name, variable, unit, equipment_hint, train,
        mean, std, min, max

    Raises:
        FileNotFoundError: if either file is missing
        ValueError: if any tag in pi_tags.csv has no telemetry row —
                    this is a data integrity error, not a warning
    """
    for path in [tags_path, telemetry_path]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required data file not found: {path}")

    tags_df = pd.read_csv(tags_path, skipinitialspace=True)
    telem_df = pd.read_csv(telemetry_path, skipinitialspace=True)

    # Normalise column names (strip whitespace, lowercase)
    tags_df.columns  = tags_df.columns.str.strip()
    telem_df.columns = telem_df.columns.str.strip()

    # Validate: every tag must have telemetry stats
    tags_set  = set(tags_df["tag_name"])
    telem_set = set(telem_df["tag_name"])
    missing   = tags_set - telem_set

    if missing:
        raise ValueError(
            f"Missing telemetry stats for {len(missing)} tag(s):\n"
            + "\n".join(f"  - {t}" for t in sorted(missing))
            + "\n\nAdd rows to historian_samples.csv before proceeding. "
              "Missing stats silently disable the telemetry quality check in Node 2."
        )

    # Merge on tag_name — left join to catch any extras in telemetry file
    merged = tags_df.merge(telem_df, on="tag_name", how="left")

    # Rename telemetry columns to avoid ambiguity
    # historian_samples has: tag_name, mean, std, min, max
    # pi_tags has: tag_name, variable, unit, equipment_hint, train
    # After merge: all present — just convert to list of dicts

    tags: list[dict] = []
    for _, row in merged.iterrows():
        tags.append({
            "tag_name":       str(row["tag_name"]).strip(),
            "variable":       str(row["variable"]).strip(),
            "unit":           str(row["unit"]).strip(),
            "equipment_hint": str(row["equipment_hint"]).strip(),
            "train":          str(row["train"]).strip(),
            "mean":           float(row["mean"]),
            "std":            float(row["std"]),
            "min":            float(row["min"]),
            "max":            float(row["max"]),
        })

    return tags


if __name__ == "__main__":
    tags = load_tags()
    print(f"Loaded {len(tags)} tags (expected 25)\n")

    # Show first 3 clean, first ambiguous, first invalid
    for i, t in enumerate(tags[:5]):
        print(f"[{i:02d}] {t['tag_name']:25s}  unit={t['unit']:6s}  "
              f"hint={t['equipment_hint']:8s}  mean={t['mean']:7.1f}  std={t['std']:.1f}")

    print("\n... (showing 5 of 25)")
    print(f"\nAll tag_names: {[t['tag_name'] for t in tags]}")