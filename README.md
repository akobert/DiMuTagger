# DiMuTagger

Development space for a **displaced di-muon tagger**: given a reconstructed
muon pair with a common vertex, decide whether it comes from a long-lived
particle (signal) or from something else.

It reads existing **LLPNanoAOD** files ([LLPNanoAOD](https://github.com/kerstinlovisa/LLPNanoAOD))
and builds on the **sidm** package ([SIDM](https://github.com/btcardwell/SIDM))
for the NanoEvents schema, the sample lists (location YAMLs), cross sections,
luminosity and the coffea-casa Dask setup. The framework (truth labels,
skims, plots, tests) follows the earlier DiMuonTagger `analysis/`, rewritten
for LLPNanoAOD input; the DiMuonTagger custom NanoAOD (`DiMuonVtx`) is not used.

Status: steps 1 (training/validation datasets) and 2 (examination code) are in
place, tested on synthetic files and run locally on one real file each of
SIDM 4Mu signal, QCD, DYJetsToLL and DoubleMuon data (see
[Checks on real files](#checks-on-real-files)). On coffea-casa (2026-12-01) the
whole notebook has run on the same signal and QCD files: the run on a Dask
worker (same counts), skims on CERN EOS, the datasets built from them and the
examination. Full samples have not run yet. The tagger itself (step 3) is not
started.

```
config.yaml               truth (LLP pdgIds, DSA matching), triggers, split, skims, dataset building
samples/samples.yaml      which SIDM samples (by SIDM location YAML and sample-name pattern)
dimutagger/
  samples.py              samples.yaml -> coffea fileset via sidm.tools.utilities.make_fileset
  schema.py               sidm's LLPNanoAODSchema + two coffea compatibility fixes
  candidates.py           dimuon-vertex candidates as flat arrays + derived quantities
  truth.py                gen-ancestry walk, DSA Delta R matching, truth labels
  processor.py            DiMuProcessor: histograms, cutflow, per-candidate parquet skims
  runner.py               executors (coffea-casa Dask via sidm), run/save helpers
  progress.py             one-line Dask progress (in notebooks, instead of coffea's stacking bars)
  storage.py              skim files: fsspec paths, or root:// on CERN EOS with an EOS token
  plotting.py             shape plots, signal efficiency, cutflow and ancestor tables
  datasets.py             skims -> train.parquet / validation.parquet
  examine.py              feature shapes, single-feature AUC ranking, correlations
  explore.py              skims read back: histograms by group, with and without cuts, cut tables
scripts/                  make_fileset, inspect_file, run, plot, build_datasets, examine_datasets
notebooks/coffea_casa.ipynb   the whole chain on coffea-casa
notebooks/explore_skims.ipynb histograms of the skims, with and without cuts (step 2)
tests/                    pytest on synthetic LLPNanoAOD files
```

## Inputs: what LLPNanoAOD provides

Only 2018 LLPNanoAODs exist so far (SIDM's `sidm/configs/ntuples/*.yaml`):
SIDM signal `BsTo2DpTo4Mu` / `BsTo2DpTo2Mu2e` (v10, `LLPnanoAODv2`), the
unskimmed backgrounds (QCD μ-enriched, TTJets, DY, WW/WZ/ZZ) and DoubleMuon
2018 data. Some backgrounds and the data sit in `LLPnanoAODv1` directories;
the one DY and one data file checked there still have every branch read here,
refitted tracks included.

A **candidate** is one row of a LLPNanoAOD muon-vertex table
(`LLPnanoAOD/plugins/MuonVertexTableProducer.cc`):

| pair_type | table | leg 1 | leg 2 |
|---|---|---|---|
| 0 `pat_pat` | `PatMuonVertex` | Muon | Muon |
| 1 `pat_dsa` | `PatDSAMuonVertex` | Muon | DSAMuon |
| 2 `dsa_dsa` | `DSAMuonVertex` | DSAMuon | DSAMuon |

Facts about those tables that the code handles:

- A row is written only if the Kalman fit is valid and the two-track DCA is
  ≤ 15 cm (or not computable), so `isValid` is always 1.
- Leg indices `originalMuonIdx1/2` (floats, like every LLPNanoAOD column) point
  at Muon or DSAMuon depending on the table.
- `vxy` is measured from (0, 0), not from the beam spot. `lxy_bs` is recomputed
  from `vx, vy` and the `BS` table (the 2018 beam spot is ~1 mm off the origin).
  Errors ignore the x–y covariance, as the producer's `vxySigma` does.
- There is no dimuon mass, pT or pointing angle. They are computed from the
  refitted tracks (`<table>RefittedTracks`, momenta at the vertex); without
  them (LLPnanoAODv1) the legs' own momenta are used and `momenta_at_vertex = 0`.
- DSAMuon has no gen match: DSA legs are matched to the nearest final-state gen
  muon in ΔR (`truth.dsa_match`, default ΔR < 0.3). Muon legs use `Muon_genPartIdx`.
- PatDSA pairs include a muon paired with its own DSA copy. `shared_segments`
  (segments the DSA leg shares with the Muon leg, from `DSAMuon_muonMatchN`)
  identifies these; truth labels them `other` (same gen muon).

Branches a file lacks become NaN and are listed under "Branches missing" in
`cutflow.md`. `scripts/inspect_file.py` shows this per file without running coffea.

## Install

**coffea-casa.** Clone DiMuTagger, then install sidm in the notebook pod with
`--user`, and restart the kernel:
`pip install --user git+https://github.com/btcardwell/SIDM.git` (or clone SIDM
into your home and `pip install --user -e <SIDM clone>`). `--user` puts it in
`~/.local`, inside your home directory, which survives server restarts; a plain
`pip install` goes into the image and is gone after a restart. SIDM's
`setup.py` declares no dependencies, so this installs nothing else: use the
image's coffea. The Dask workers get a copy of the pod's sidm from
`runner.make_dask_client` (`runner.ship_sidm_to_workers`: its Python files and
its `configs/` and `data/` files, unpacked on each worker as it starts), so they
run the same sidm as the notebook, and DiMuTagger the same way
(`runner.ship_package_to_workers`). Until 2026-12-10 the workers pip-installed
sidm from GitHub as they started; `make_dask_client(sidm_spec=...)` (notebook
`SIDM_SPEC`, `run.py --sidm-spec`) still does that. The Dask scheduler runs
in its own pod, and recent Dask unpickles every task graph there; coffea's
processing tasks carry `DiMuSchema` (dimutagger, built on sidm's schema), so
`runner.ship_packages_to_scheduler` sends both packages' Python files there as
zips. Without it the scheduler logs "Error during deserialization of the task
graph" and the run hangs after preprocessing (found on coffea-casa 2026-12-01).
`make_executor("dask")` does both.

**Locally** (Python ≥ 3.10): `pip install -r requirements.txt`, then
`pip install -e <SIDM checkout>` or `export SIDM_PATH=<SIDM checkout>`.

Three compatibility fixes live in `dimutagger/schema.py`, so SIDM itself is unchanged:
- coffea ≥ 2025.x validates `PtEtaPhiMCandidate` records and LLPNanoAOD's
  DSAMuon has no `mass`: `DiMuSchema` adds `DSAMuon_mass` (muon mass) through
  coffea's `full_like_items` hook, as coffea does for `Photon_mass`.
- The same validation rejects GenPart records holding both `pt, eta, phi` and
  LLPNanoAOD's extra `px, py, pz`: `DiMuSchema` renames those to
  `GenPart_extPx/extPy/extPz` (coffea's `rename_items` hook).
- coffea's `local2global` rejects float indices: the same patch SIDM applies
  in `sidm_processor.py` is installed (that module needs fastjet).

## Workflow

```bash
python3 scripts/make_fileset.py --tag test --max-files 2          # filesets/test.json (xcache paths)
python3 scripts/inspect_file.py <one or more LLPNanoAOD files>     # branches, versions, index sanity
python3 scripts/run.py --fileset filesets/test.json --maxchunks 1 --skim-dest /some/dir/skims
python3 scripts/plot.py outputs/test/hists.coffea
python3 scripts/build_datasets.py outputs/test/summary.json --out datasets/test
python3 scripts/examine_datasets.py datasets/test
```

On coffea-casa, run `run.py --executor dask` (scheduler `tls://localhost:8786`)
with a `--skim-dest` the workers can write (an EOS area, see below), or use
[`notebooks/coffea_casa.ipynb`](notebooks/coffea_casa.ipynb), which runs all of the above.
With Dask, both first wait up to 10 minutes for a worker (`WORKER_WAIT` in the
notebook, `--worker-wait` for `run.py`; `runner.wait_for_workers`) and stop
with what to check if none joins, instead of hanging at the first task. The
wait queues a small task meanwhile: coffea-casa's adaptive cluster starts
workers only for work, and after a server relaunch it may have none.
The notebook's `MAX_FILES` can also differ per sample, e.g. `{"QCD_*": 10, "*": 1}`
(the first matching pattern wins). With `SKIP_BAD_FILES` (notebook, default on) or
`run.py --skipbadfiles`, input files that cannot be opened or are corrupt are
skipped instead of stopping the run, and listed at the end and in `summary.json`
(`skipped_files`). coffea's own option skips only files that fail to open; a
corrupt basket fails later, in decompression, and is now covered too
(`runner.bad_file_errors`). Skipped files count nowhere, `sumw` included.
With Dask, coffea makes no retry of its own for such a file. So after the whole
run each file without output is opened on a worker and the branches processing
read are read whole (`runner.check_file`; coffea records them in the metrics),
and the files that read now get one more pass
(`runner.run(retry_skipped=1)`); those that work then are listed as
`recovered_files`. The list at the end groups the files still without output by
the error found (with the branch for a corrupt basket), or says that the file
reads now. These reasons are in `summary.json` too (`skip_reasons`). A retry
that fails as a whole leaves the first pass's results as they were.
Without a skim destination the run still gives the histograms, cutflow and
plots, but no training datasets. Outside coffea-casa,
`make_fileset.py --redirector root://cmseos.fnal.gov/` replaces the
`root://xcache//` paths.

### Skims on EOS

The Dask workers write the skims, and on coffea-casa they share no disk with
the notebook pod; their CMS token is read-only (`storage.read:/`, checked
2026-11-30). So the skims go to a CERN EOS area (e.g. CERNBox), written with an
EOS token that the owner makes on lxplus for one directory.

1. On lxplus: create the directory, then a token for it. Use the
   `/eos/user/<i>/<user>/` form of the path (`/eos/home-<i>/...` is only how
   lxplus mounts it; `eos token` rejects it):

   ```bash
   mkdir -p /eos/user/<i>/<user>/DiMuSkims
   eos root://eosuser.cern.ch token --path /eos/user/<i>/<user>/DiMuSkims/ --permission rwx --tree \
       --expires $(( $(date +%s) + 7*24*3600 ))
   ```

   The token allows reading and writing under that directory only, until it
   expires (7 days here). A single token can't be revoked, so keep it short
   and make a new one when needed.
2. In a coffea-casa terminal: save it, readable only by you.

   ```bash
   cat > ~/.eos_dimuskims_token     # paste the token, Enter, Ctrl-D
   chmod 600 ~/.eos_dimuskims_token
   ```
3. In the notebook: `SKIM_DEST = "root://eosuser.cern.ch//eos/user/<i>/<user>/DiMuSkims/" + TAG` and
   `SKIM_TOKEN_FILE = "~/.eos_dimuskims_token"`, then run the probe cell. With the scripts:
   `run.py --skim-dest ... --skim-token-file ~/.eos_dimuskims_token`, and the same
   `--skim-token-file` for `build_datasets.py` (or `skim.token_file` in `config.yaml`).

The token is read in the pod when the processor is created and reaches the
workers inside it; files are written and read with the XRootD Python client,
with `?authz=<token>` on each URL (`dimutagger/storage.py`). `summary.json`,
`hists.coffea` and the manifests store the plain URLs, and errors show the
token as `<token>`. Never commit or paste the token.

What has been checked: from the pod, `xrdcp` with the token wrote to CERNBox
with coffea-casa's XCache client plugin and CMS token loaded, as on the
workers. The Python-client code is tested against a fake XRootD module
(`tests/test_storage.py`). On coffea-casa (2026-12-01), the probe cell and a
two-file run wrote to CERNBox from a Dask worker, including creating
subdirectories. Run the probe cell again after changing the token or the
destination.

### Samples

`samples/samples.yaml` groups SIDM samples by role. Enabled by default: both
SIDM signals, QCD μ-enriched, TTJets, DYJetsToMuMu and WW/WZ/ZZ (unskimmed).
`drell_yan_ll` (DYJetsToLL, overlaps DYJetsToMuMu) and `data_2018` are off and
can be selected with `--groups`. Dataset names are the SIDM sample names, so
`sidm.tools.utilities.get_xs` finds the cross sections.

### Truth labels

Each leg's gen muon is walked up the mother chain. A candidate gets the first label that applies:

| label | condition |
|---|---|
| `signal` | both legs matched to *distinct* gen muons from the same LLP (dark photon, pdgId 32) |
| `llp_partial` | an LLP is involved, but not both legs from the same one (e.g. one muon from each dark photon) |
| `heavy_flavour` | a leg has an open b/c hadron ancestor |
| `prompt` | both legs `isPrompt`, or from a prompt quarkonium |
| `unmatched` | a leg has no gen match |
| `other` | the rest, including two legs matched to the same gen muon |
| `data` | no GenPart |

### Processor outputs (`outputs/<tag>/`)

- `hists.coffea`: per dataset, histograms with `category` × `pair_type` axes
  (mass, pT, Lxy and significance, χ²/ndof, cos α, DCA, ΔR, isolation, hit
  pattern, leg pT/η/dxy significance, ...), the Lxy residual for signal, the
  gen LLP→μμ efficiency vs true Lxy per pair type (`llp_den`, `llp_num`), and
  ancestor tables; plus the cutflow, `sumw` and missing branches.
- `summary.json`: per-dataset metadata, `sumw` (genWeight sum over the events
  in the files, the normalisation as in SIDM), `sumw_runs` (Runs tree, a
  cross-check only: SIDM's census found it undercounts in some signal files),
  files processed, skim file list, and the input files that gave no output
  (`skipped_files`, runs without `--maxchunks`), with why (`skip_reasons`), and
  those that gave output only on the retry (`recovered_files`).
- Skims (`<skim dest>/<dataset>/<file>_<start>-<stop>.parquet`): one parquet
  file per chunk, one row per candidate, ~300 columns: the
  vertex-table columns, derived quantities (`lxy_bs`, `lxy_bs_sig`, `mass`,
  `cos_alpha_xy`, `shared_segments`, ...), both legs (`mu1_*`, `mu2_*`,
  including refitted-track variables `mu*_refit_*`), triggers (`HLT_*`,
  `trigger_any`), truth (`label`, `mu*_gen_*`, `gen_lxy`), `weight`
  (genWeight), `split_u`, and the dataset metadata. By default every candidate
  is written. `skim.preselection` (e.g. `["trigger_any == 1"]`) writes only the
  candidates passing it, which keeps large background runs small (QCD loses
  ~99 % to the trigger); histograms and the cutflow still count every
  candidate, `skim_rows` the ones written.

### Training and validation datasets (`build_datasets.py`)

From the skims, per `dataset` in `config.yaml`:
- **Preselection**: pandas query strings (none by default).
- **Target**: 1 for `signal` candidates in signal samples; 0 for every
  candidate in background samples and for the non-signal candidates of signal
  samples (`signal_sample_negatives`, e.g. `llp_partial`: hard negatives).
  Data is never used.
- **Split**: by event, from a hash of (run, lumi, event, seed):
  `split_u < 0.3` → validation, else train.
- **Weights**: `weight` (genWeight), `xsec_weight` (lumi·xs/sumw·genWeight),
  `sample_weight` (each dataset sums to 1), and a default `train_weight`:
  signal samples equal, background by cross section, signal-sample negatives
  25 % of the background total, each class summing to 1 per split.
- **Reweighting** (`weights.reweight`, off by default): the background is
  reweighted so its distribution of one column (e.g. `pt`) matches the
  signal's, per pair type, with factors from the train split. The tagger then
  can't separate on that column; bins without signal get weight 0.
- Output: `train.parquet`, `validation.parquet`, `manifest.json/.md` (counts per
  dataset, split, class and pair type, effective rows per split and class, and
  what the reweighting did).
- Memory: the skims are read one file at a time; selected rows wait in
  temporary files (`<out>/.parts`, removed at the end), and only the ten or so
  columns the weights need stay in memory for all rows. On 1.6 M synthetic
  rows this peaks at 0.9 GB, against 10 GB when everything was loaded at once.
  The build logs the peak memory of its Python process.

### Examination (`examine_datasets.py`)

`report.md` and `features.csv`: composition tables; per feature and pair-type
group, NaN fraction per class, weighted means, single-feature ROC AUC (signal vs
background) and train-vs-validation KS distance per class. Plots: signal vs
background, train vs validation, for the best features by AUC (or a given
list), and weighted correlation matrices.

Memory: the bookkeeping columns (split, class, pair type, weight, sample,
label) stay in memory and the features are read one at a time
(`examine.Dataset`); only the correlation plots hold up to `top_corr` (20)
features of one pair-type group together. On 1.6 M synthetic rows this peaks at
0.85 GB, against 5.3 GB when the whole dataset was loaded, with the same
outputs. `examine.load(directory, columns=[...])` still gives a frame of the
columns you name.

### Exploring the skims (`explore_skims.ipynb`)

[`notebooks/explore_skims.ipynb`](notebooks/explore_skims.ipynb) reads a run's
skims back (through its `summary.json`, from EOS with the token) and draws
histograms of any skim column: by truth label, sample, process or pair type,
without and with cuts, one selection through a sequence of cuts, and the
background stacked by process for the run's luminosity. It also gives cut
tables per group. Cuts are pandas expressions on skim columns, as in
`dataset.preselection`. Weights: unit-area shapes (genWeight), candidate counts,
or expected candidates (lumi · xs / sumw · genWeight). The functions are in
`dimutagger/explore.py`, for use in any notebook. It needs no Dask workers;
`MAX_ROWS_PER_DATASET` and `COLUMNS` keep memory down on full samples.

## Tests

```bash
SIDM_PATH=<SIDM checkout> python3 -m pytest
```

`tests/synthetic.py` writes three LLPNanoAOD-like files with hand-built events:
an LLPnanoAODv2-like SIDM signal (two dark photons, one decaying inside the
tracker into PAT muons and one outside it into DSA muons, plus a PAT muon with
its own DSA copy), an LLPnanoAODv1-like QCD file without refitted tracks
(b→c→μ, decays in flight, prompt J/ψ, a bad leg index), and a data file. The
tests check every candidate's truth label, the derived quantities, cutflow,
histograms, the datasets' targets/splits/weights, the examination, sample
filesets from SIDM's real YAMLs, the futures and Dask executors (workers
without the repository, and a scheduler process without dimutagger or sidm), the
one-line Dask progress, skims written to and read back from a fake EOS area
through a fake XRootD client (the token never saved), the skim exploration
functions, and both notebooks end to end.

## Checks on real files

Run locally (2026-11-30) on the first file of `4Mu_500GeV_1p2GeV_9p6mm`,
`QCD_Pt50To80`, `DYJetsToLL_M50` and `DoubleMuon_2018C`:

- All expected branches present in all four; leg and refitted-track indices
  in range. No file has `DSAMuon_mass`, and GenPart carries `px, py, pz`
  (both handled in `schema.py`).
- The dark photon (pdgId 32) is the direct mother of 99% of gen-matched signal
  muons.
- The signal file's Runs tree holds 20 cumulative entries (164, 334, … 3437):
  their sum is ~10x the events in the file. Normalisation uses the Events
  genWeight sum; Runs values are cross-checks only.
- DSA ΔR to the nearest gen muon has no clear plateau: in signal 42 % of DSA
  legs are within 0.05, 64 % within 0.3; in prompt DY 45 % are beyond 1
  (fakes, duplicates or cosmics). 0.3 is kept, but it is a soft choice.
- Signal efficiency (LLP→μμ with a signal candidate) is ≥ 0.9 up to Lxy ≈ 15 cm,
  ~0.5 at 1 m, < 0.1 beyond 2.5 m; DSA–DSA pairs find only ~20 % even at
  1–2.5 m (very collimated muons at m = 1.2 GeV), PAT–DSA carries most of the
  displaced efficiency. A signal decay often has more than one signal
  candidate (7171 for 3410 decays).
- About 0.5 kB of skim per candidate: one QCD_Pt50To80 file (19k events) gives
  31k candidates, ~16 MB. Running every unskimmed background file would give
  over a TB, so use `--max-files` (or a preselection) for full runs.
- On coffea-casa (2026-12-01), the signal and QCD files above ran on one Dask
  worker with the same counts (7171 signal candidates for 3410 decays; 31235
  QCD candidates), and their skims were written to CERNBox. The worker peaked
  at 0.5 GB of its 4.1 GB, but each file was a single small chunk (3.4k and
  19k events); 100k-event chunks have not been measured. The notebook pod then
  read the skims back from EOS and built the datasets (all 78791 rows used,
  7171 signal, validation fraction 0.302), and the examination ran.
- With only these two files, the best single features are mostly kinematic:
  dimuon `pt` (AUC 0.90), the legs' pt and their errors, and `trigger_any`
  (0.84). Among the vertex features, `cos_alpha_xy` ranks highest (0.85). Much
  of this separates a 500 GeV signal from QCD_Pt50To80 rather than displaced
  decays from background. The legs' `etaErr`/`phiErr` exist only for DSA legs
  and `trkPt` only for PAT legs, so their NaN fractions follow the pair type;
  AUCs use the finite values only.

- On coffea-casa (2026-12-02), `QCD_Pt-120To170 .../output_1002.root` failed
  every retry with `DecompressionError('lzma data error')`: a corrupt basket.
  Runs now skip and list such files.
- On coffea-casa (2026-12-03), the `bkg10` dataset build killed the notebook
  server every time ("Document session error", then a server restart). It held
  all skims in memory and copied them 3–4 times, which likely went over the
  pod's memory limit; the build now streams them (see above).
- On coffea-casa (JupyterLab 4.5, jupyter-collaboration 4.3, ipykernel 7.2),
  outputs updated in place (`display(..., display_id=True)`) never show, so the
  notebook's one-line Dask progress was invisible. It is now an ipywidgets
  widget, and each stage's last line is printed, e.g.
  `Processing done: 2412/2412 chunk in 1:23:45`: that is how long it took.
  The widget does not always show there either: at times only "Error
  displaying widget: model not found" appears, with no line at all. So the
  notebook now prints the line once a minute instead (`PROGRESS = "print"`;
  `runner.run(progress="print")`).
- In the `bkg_lowpt` run (2026-12-03, 1126 files), 74 input files gave no
  output: 68 of 100 for `QCD_Pt120To170` and 4 of 10 for `QCD_Pt800To1000`, as
  in earlier runs, but also the only `4Mu_500GeV_5p0GeV_40p0mm` file, which
  the day before gave 44k candidates, so that signal point dropped out. Runs now
  retry such files once and say why each one that still fails does.
- The first version of that retry crashed the rerun of `bkg_lowpt`, first
  pass included, with `ValueError: Empty list provided to reduction`. coffea's
  Dask preprocessing opens only the files whose metadata it has not cached (in
  the retry, the 3 that had not opened) and fails when none of a group of them
  opens. The files are now checked before the retry and only those that read
  are retried. When coffea fails that way anyway (also on a run repeated in the
  same kernel), the pass is run again with no cached metadata, and a failed
  retry leaves the first pass's results as they were.
- In the same session the pod's memory (8 GiB limit) reached the limit for
  about 40 s, just after the dataset build: the examination, which loaded the
  whole dataset into a kernel already holding ~4 GB from the run. It now reads
  one feature at a time (see Examination).
- The next `bkg_lowpt` run (2026-12-03) went through, but checking the 74
  files took 1 h 01 min, against 3.5 min to process all 1126: the check read
  every branch of each file through xcache, most of them branches processing
  never reads (so probably not cached). It now reads only the branches
  processing read; its log line says how many. One `QCD_Pt30To50` file
  worked on the retry. 68 of the 100 `QCD_Pt120To170` files gave no output:
  65 failed in `GenPart_eta` with `lzma data error` (processing reads it for
  the truth labels) and 3 timed out during the check (`Operation expired`), so
  they were not retried. 4 of the 10 `QCD_Pt800To1000` files failed in
  `GenPart_eta` too. The only `4Mu_500GeV_1p2GeV_0p19mm` file, which gave
  88–92k candidates in earlier runs, failed too: the check found `lzma data
  error` in `SubGenJetAK8_eta`, a branch processing never reads, so why
  processing failed on it is not known.
- The rerun on 2026-12-10 (after the worker fixes below) went through in about
  10 min. `4Mu_500GeV_1p2GeV_0p19mm` and the `QCD_Pt30To50` file gave output
  this time. The same 68 `QCD_Pt120To170` files gave none: 66 with `lzma data
  error` in `GenPart_eta`, and 2 (`output_104`, `output_1015`) that xcache and
  the CMS global redirector cannot open at all (the source does not serve
  them); likewise the same 4 `QCD_Pt800To1000` files. Decoding every
  compressed block of three of them through xcache (cramjam, and Python's
  `lzma`, which checks each block's CRC) found 1–5 bad blocks per file, all
  in the first few `GenPart_eta` baskets, out of 12–24k: in each, the bytes
  from a 4 KiB file boundary to the block's last byte are zeros, and the bytes
  after it are intact. A cache does not know where ROOT's blocks end, so the
  files were most likely written damaged. These 72 files are listed in
  `samples/damaged_files.json` (the `census_skip` of `qcd_muenriched`), so
  runs leave them out and take the next files in SIDM's list instead. More of
  those two samples are probably damaged (68 of the first 100 `QCD_Pt120To170`
  files, 4 of the first 10 `QCD_Pt800To1000`; they have 4507 and 5022 files):
  runs still skip any such file on their own, and it can be added to the list.

Still open:
- coffea-casa's adaptive scaling once retired the only worker in the middle of a
  run (2026-12-01). Its results were lost and no worker came back, so the
  progress bar stopped. If that happens, look for `Retire worker names` in the
  scheduler log, then interrupt, restart the server (File → Hub Control Panel)
  and rerun.
- coffea-casa's cluster then gave no worker at all (2026-12-04, and on 12-07
  even with a fixed 20 workers set). Earlier on 12-07 it gave one worker at a
  time, and the cluster itself removed them with `condor_rm` while they ran a
  task (user `cms-jovyan`; one had used 267 MB of the 4096 MB it requested), so
  the run failed with `KilledWorker`. Reported to UNL tech support. To check:
  the worker count (`print(client)`), `condor_q` (worker jobs run as
  `cms-jovyan`), `condor_q -allusers -totals`, and `condor_history <job>` for
  a worker named `htcondor--<job>.0--`.
- On 2026-12-10, with workers back and adaptive scaling (the default after
  every server relaunch), the run failed the same way at the very end of
  preprocessing (1067 of 1126 files, 22 min). The scheduler log showed 4
  workers dropping within 5 s while running the same task, and
  `condor_history` gave "via condor_rm (by user cms-jovyan)" for all four
  (about 160 MB used of 4096 MB): when it scales down, the cluster cancels its
  own busy workers. Its retire call lists the names it gave its workers
  (`CoffeaCasaCluster-N`, up to 136 in that run) and the names they register
  with (`htcondor--<job>.0--`), which never match. A run now lets a task lose
  up to 25 workers before Dask gives up on it, instead of 4
  (`runner.tolerate_lost_workers`, `run(allowed_failures=...)`). A fixed
  number of workers in the Dask panel avoids the cancellations altogether.
- Later on 2026-12-10 a run stopped at 934 of 1126 preprocessed files and
  waited 3 h with no workers. Every worker job had exited by itself (condor
  "completed", exit code 1, ~200 MB used) 1.3–2.5 min after it started, on
  both red-cac441 and red-cac442; one was held with a Docker "failed to set up
  container networking" error. Workers started without our plugins lived on
  (over 7 min); one that started after the notebook had registered the sidm
  pip install was gone within 1.5 min, while a worker already running took the
  install (55 s) and survived. Most likely cause: a new worker sets up its
  plugins as part of starting, within a time limit (Dask's `death_timeout`),
  and the install used most of it. sidm is now copied from the notebook
  instead (`runner.ship_sidm_to_workers`), which takes well under a second.
  The cluster also keeps counting ended jobs as its workers (the name mismatch
  above): once its maximum of 50 had all ended, it started no more, and "Lost
  all workers" had discarded every finished result. Only a server relaunch
  recovers from that. Reported to UNL tech support. To look: the Dask
  scheduler runs in the same process as the cluster object, so
  `client.run_on_scheduler` can find it (`gc`) and read its planned workers,
  their condor job ids and its scaling log.
- With the workers fixed (sidm copied, 2026-12-10), the next run failed while
  merging chunk outputs: `ValueError: axes not mergable`. Workers on Xeon
  E5-2650 v3 nodes (129.93.182.127/.128, no AVX-512) built different
  log-spaced bin edges than the newer AVX-512 node (129.93.183.30) and the
  notebook pod, with the same numpy 2.4.2: numpy's maths routines differ with
  AVX-512, in the last bit, and histograms whose edges differ at all can't be
  added. The processor now rounds those edges to 12 significant digits
  (`processor._round_edges`), so every machine gets the same ones. Outputs
  saved before that have the unrounded edges (different by < 1e-12) and can't
  be added to newer ones. The first rerun after that fix still failed: workers
  left running from the earlier run kept the old processor, because Dask's
  `UploadFile`, which shipped DiMuTagger then, reloads only the top-level
  package. DiMuTagger now goes to the workers like sidm, and a new upload
  replaces every module on workers already running.
- Histogram ranges on full samples.
- Run 3: no LLPNanoAODs yet; era is carried as metadata only.
