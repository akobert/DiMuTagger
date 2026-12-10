#!/usr/bin/env python3
"""Run DiMuProcessor over a fileset; save outputs/<tag>/hists.coffea and summary.json.

    # quick local check: one chunk per dataset
    python3 scripts/run.py --fileset filesets/test.json --maxchunks 1

    # coffea-casa, Dask scheduler at tls://localhost:8786, skims on CERN EOS
    python3 scripts/run.py --fileset filesets/v1.json --executor dask \\
        --skim-dest root://eosuser.cern.ch//eos/user/<i>/<user>/DiMuSkims/v1 \\
        --skim-token-file ~/.eos_dimuskims_token

<tag> is the fileset file name without .json, unless --tag is given. Skims are
written only with --skim-dest (or skim.dest in the config); Dask workers write
them, so the destination must be writable from the workers. On coffea-casa that
means an EOS area plus a token for it (README, "Skims on EOS").
"""

import argparse
import os
import sys
import time

import _bootstrap  # noqa: F401

from dimutagger import runner  # noqa: E402
from dimutagger.config import load_config  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fileset", required=True, help="fileset JSON (from make_fileset.py)")
    parser.add_argument("--executor", choices=["iterative", "futures", "dask"], default="iterative")
    parser.add_argument("--workers", type=int, default=4, help="processes for --executor futures")
    parser.add_argument("--scheduler", help="Dask scheduler address (default %s)" % runner.DEFAULT_SCHEDULER)
    parser.add_argument("--sidm-spec", help="pip spec to install sidm on the Dask workers (default: copy the local sidm there)")
    parser.add_argument("--worker-wait", type=float, default=600,
                        help="seconds to wait for a first Dask worker before giving up (default 600; 0: for good)")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--maxchunks", type=int, help="at most this many chunks per dataset")
    parser.add_argument("--max-files", type=int, help="at most this many files per dataset")
    parser.add_argument("--skim-dest", help="fsspec URL or path for per-candidate parquet skims")
    parser.add_argument("--skim-token-file", help="file holding an EOS token for a root:// --skim-dest")
    parser.add_argument("--group", nargs="+", help="only datasets of these sample groups")
    parser.add_argument("--role", nargs="+", help="only datasets of these roles (signal/background/data)")
    parser.add_argument("--process", nargs="+", help="only datasets of these processes")
    parser.add_argument("--dataset", nargs="+", help="only datasets whose name matches these globs")
    parser.add_argument("--config", help="config YAML (default config.yaml)")
    parser.add_argument("--skipbadfiles", action="store_true",
                        help="skip input files that cannot be opened or are corrupt (listed at the end)")
    parser.add_argument("--tag", help="output tag (default: fileset file name)")
    parser.add_argument("--output", help="output file (default outputs/<tag>/hists.coffea)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from dimutagger.processor import DiMuProcessor

    tag = args.tag or os.path.splitext(os.path.basename(args.fileset))[0]
    output = args.output or runner.default_output_path(tag)
    fileset = runner.load_fileset(args.fileset, groups=args.group, roles=args.role, processes=args.process,
                                  datasets=args.dataset, max_files=args.max_files)
    if not fileset:
        sys.exit("No datasets left after the --group/--role/--process/--dataset selection.")
    nfiles = sum(len(entry["files"]) for entry in fileset.values())
    print("%d datasets, %d files, executor %s" % (len(fileset), nfiles, args.executor))

    config = load_config(args.config)
    proc = DiMuProcessor(config, skim_dest=args.skim_dest, skim_token_file=args.skim_token_file)
    print("skims: %s%s" % (proc.skim_dest or "off (no --skim-dest)", " (EOS token)" if proc._skim_token else ""))

    executor = runner.make_executor(args.executor, workers=args.workers, scheduler=args.scheduler,
                                    sidm_spec=args.sidm_spec)
    if args.executor == "dask":
        try:
            runner.wait_for_workers(executor.client, timeout=args.worker_wait or None)
        except RuntimeError as error:
            sys.exit(str(error))
    start = time.time()
    result = runner.run(fileset, proc, executor, chunksize=args.chunksize, maxchunks=args.maxchunks,
                        skipbadfiles=args.skipbadfiles)
    record = runner.result_record(result, fileset, config, args=vars(args), tag=tag,
                                  skim_dest=proc.skim_dest, wall_time=time.time() - start)
    runner.save(record, output)

    out = result["output"]
    print("\n%-40s %10s %10s %8s %8s %8s %8s %10s" % ("dataset", "events", "cands", "pat_pat", "pat_dsa",
                                                     "dsa_dsa", "signal", "skim rows"))
    for name in sorted(out):
        cut = out[name]["cutflow"]
        print("%-40s %10d %10d %8d %8d %8d %8d %10d" % (
            name, cut["events"], cut["candidates_used"], cut["candidates_pat_pat"], cut["candidates_pat_dsa"],
            cut["candidates_dsa_dsa"], cut["cat_signal"], cut["skim_rows"]))
        if out[name]["missing"]:
            print("    missing in input: %d branches/collections (see cutflow.md from plot.py)" %
                  len(out[name]["missing"]))
    for line in runner.skipped_report(result):
        print(line)
    rel = os.path.relpath(output)
    print("\nsaved %s and summary.json (%.1f s)" % (output if rel.startswith("..") else rel, record["wall_time"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
