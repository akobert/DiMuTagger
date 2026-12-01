#!/usr/bin/env python3
"""Build the training and validation datasets from the per-candidate skims.

    python3 scripts/build_datasets.py outputs/v1/summary.json --out datasets/v1
    python3 scripts/build_datasets.py outputs/v1/summary.json --out datasets/v1 \\
        --skim-dir /path/to/copied/skims          # skims moved since the run

Reads the skim files listed in summary.json (written by run.py), applies
dataset.preselection from the config, sets target / split / weights and writes
<out>/train.parquet, <out>/validation.parquet and <out>/manifest.{json,md}.
Needs pandas and pyarrow only (no coffea). root:// skims also need fsspec-xrootd,
or, for skims on CERN EOS, the XRootD Python client and --skim-token-file.
"""

import argparse
import os
import sys

import _bootstrap  # noqa: F401

from dimutagger import datasets  # noqa: E402
from dimutagger.config import REPO_DIR, load_config  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary", help="summary.json from scripts/run.py")
    parser.add_argument("--out", help="output directory (default datasets/<tag>)")
    parser.add_argument("--skim-dir", help="read skims from <skim-dir>/<dataset>/*.parquet instead")
    parser.add_argument("--skim-token-file", help="file holding the EOS token for skims on a root:// EOS area")
    parser.add_argument("--config", help="config YAML (default config.yaml)")
    parser.add_argument("--dataset", nargs="+", help="only datasets matching these globs")
    args = parser.parse_args(argv)

    summary = datasets.load_summary(args.summary)
    cfg = load_config(args.config)
    out = args.out or os.path.join(REPO_DIR, "datasets", summary.get("tag") or "default")
    manifest = datasets.build(summary, cfg, out, skim_dir=args.skim_dir, datasets=args.dataset,
                              storage_options=cfg["skim"]["storage_options"], token_file=args.skim_token_file)
    totals = {}
    for row in manifest["counts"]:
        key = (row["split"], row["target"])
        totals[key] = totals.get(key, 0) + row["rows"]
    for (split, target), n in sorted(totals.items()):
        print("  %-10s %-10s %10d candidates" % (split, "signal" if target == 1 else "background", n))
    print("wrote %s (see manifest.md)" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
