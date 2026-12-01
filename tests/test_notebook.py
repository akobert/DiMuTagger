"""Execute the coffea-casa notebook's code cells on the synthetic files (iterative executor)."""

import json
import os

from conftest import REPO

NOTEBOOK = os.path.join(REPO, "notebooks", "coffea_casa.ipynb")


def test_coffea_casa_notebook(synthetic_fileset, tmp_path, monkeypatch):
    with open(NOTEBOOK) as handle:
        nb = json.load(handle)
    monkeypatch.chdir(os.path.dirname(NOTEBOOK))
    overrides = {"FILESET": synthetic_fileset, "EXECUTOR": "iterative", "CHUNKSIZE": 2, "MAXCHUNKS": None,
                 "MAX_FILES": None, "SAMPLES": None, "SKIM_DEST": str(tmp_path / "skims"), "SKIM_TOKEN_FILE": None,
                 "OUTPUT": str(tmp_path / "out" / "hists.coffea"), "DATASETS_OUT": str(tmp_path / "ds")}
    ns = {}
    seen_parameters = False
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        exec(compile("".join(cell["source"]), "coffea_casa.ipynb", "exec"), ns)
        if "parameters" in cell["metadata"].get("tags", []):
            ns.update(overrides)
            seen_parameters = True
    assert seen_parameters
    out = ns["record"]["output"]
    assert sum(o["cutflow"]["cat_signal"] for o in out.values()) == 2
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "ancestors.md").exists()
    assert (tmp_path / "out" / "plots" / "nb" / "llp_efficiency.png").exists()
    assert (tmp_path / "ds" / "train.parquet").exists() and (tmp_path / "ds" / "examine" / "report.md").exists()
