#!/usr/bin/env python3
"""Write a coffea fileset JSON from samples/samples.yaml and sidm's location YAMLs.

    python3 scripts/make_fileset.py --tag v1                       # enabled groups, all files
    python3 scripts/make_fileset.py --tag test --max-files 2
    python3 scripts/make_fileset.py --tag sig --groups sidm_4mu --sample '4Mu_500GeV_*'
    python3 scripts/make_fileset.py --tag lpc --redirector root://cmseos.fnal.gov/   # outside coffea-casa

Output: filesets/<tag>.json (or --output). Paths are root://xcache//... as in
sidm's YAMLs (coffea-casa) unless --redirector is given.
"""

import argparse
import os
import sys

import _bootstrap  # noqa: F401

from dimutagger import samples  # noqa: E402
from dimutagger.config import REPO_DIR  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="fileset name")
    parser.add_argument("--samples", help="samples YAML (default samples/samples.yaml)")
    parser.add_argument("--groups", nargs="+", help="these groups only (also disabled ones)")
    parser.add_argument("--role", nargs="+", choices=samples.ROLES, help="only these roles")
    parser.add_argument("--sample", nargs="+", help="only SIDM sample names matching these globs")
    parser.add_argument("--max-files", type=int, help="at most this many files per sample")
    parser.add_argument("--redirector", help="replace root://xcache// with this, e.g. root://cmseos.fnal.gov/")
    parser.add_argument("--output", help="default filesets/<tag>.json")
    args = parser.parse_args(argv)

    groups = samples.select_groups(samples.load_samples(args.samples), args.groups, args.role)
    if not groups:
        sys.exit("no sample groups selected")
    fileset, problems = samples.build_fileset(groups, max_files=args.max_files, redirector=args.redirector,
                                              sample_patterns=args.sample)
    out = args.output or os.path.join(REPO_DIR, "filesets", "%s.json" % args.tag)
    samples.write_fileset(fileset, out)
    print("%-40s %-12s %-16s %7s %12s" % ("sample", "role", "group", "files", "xs [pb]"))
    for name in sorted(fileset):
        m = fileset[name]["metadata"]
        print("%-40s %-12s %-16s %7d %12s" % (name, m["role"], m["group"], m["nfiles"],
                                              "-" if m["xs_pb"] is None else "%.4g" % m["xs_pb"]))
    for p in problems:
        print("WARNING: " + p)
    print("wrote %s (%d samples, %d files)" % (out, len(fileset), sum(len(e["files"]) for e in fileset.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
