#!/usr/bin/env python3
"""Examine the training / validation datasets: feature shapes, ranking, correlations.

    python3 scripts/examine_datasets.py datasets/v1
    python3 scripts/examine_datasets.py datasets/v1 --groups all dsa_dsa --features lxy_bs_sig mass dca

Writes <datasets>/examine/ (or --outdir): report.md, features.csv (every
feature) and plots/<group>/<feature>.png (the --plot-top best features by
single-feature AUC, or every --features entry), plus
plots/<group>/correlation_{signal,background}.png.
"""

import argparse
import sys

import _bootstrap  # noqa: F401

from dimutagger import examine  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", help="directory with train.parquet and validation.parquet")
    parser.add_argument("--outdir", help="default <directory>/examine")
    parser.add_argument("--features", nargs="+", help="features to examine (default: all numeric non-bookkeeping)")
    parser.add_argument("--groups", nargs="+", choices=list(examine.GROUPS), help="pair-type groups")
    parser.add_argument("--no-plots", action="store_true", help="tables only")
    parser.add_argument("--top-corr", type=int, default=20, help="features in the correlation matrices")
    parser.add_argument("--plot-top", type=int, default=40,
                        help="without --features: plot the N best features (by AUC) per group")
    parser.add_argument("--plot-all", action="store_true", help="plot every feature (slow: hundreds)")
    args = parser.parse_args(argv)
    examine.run(args.directory, args.outdir, features=args.features, groups=args.groups,
                plots=not args.no_plots, top_corr=args.top_corr, plot_top=None if args.plot_all else args.plot_top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
