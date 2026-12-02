"""Execute the coffea-casa notebook's code cells on the synthetic files (iterative executor).

Then, in a fresh namespace, only the first code cell, Settings and the dataset and
examination cells, as when trying another preselection on a saved run.
"""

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
                 "OUTPUT": str(tmp_path / "out" / "hists.coffea"), "DATASETS_OUT": str(tmp_path / "ds"),
                 "DATASET_PRESELECTION": None, "DATASET_WEIGHTS": None, "SKIM_PRESELECTION": None}
    code = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]

    def execute(cells, overrides):
        ns, seen_parameters = {}, False
        for cell in cells:
            exec(compile("".join(cell["source"]), "coffea_casa.ipynb", "exec"), ns)
            if "parameters" in cell["metadata"].get("tags", []):
                ns.update(overrides)
                seen_parameters = True
        assert seen_parameters
        return ns

    ns = execute(code, overrides)
    out = ns["record"]["output"]
    assert sum(o["cutflow"]["cat_signal"] for o in out.values()) == 2
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "ancestors.md").exists()
    assert (tmp_path / "out" / "plots" / "nb" / "llp_efficiency.png").exists()
    assert (tmp_path / "ds" / "train.parquet").exists() and (tmp_path / "ds" / "examine" / "report.md").exists()

    # another preselection on the saved run: first code cell, Settings, datasets, examination
    build = next(i for i, c in enumerate(code) if "datasets.build(" in "".join(c["source"]))
    again = execute([code[0], code[1], code[build], code[build + 1]],
                    dict(overrides, DATASET_PRESELECTION=["trigger_any >= 0"], DATASET_WEIGHTS={"background": "equal"},
                         DATASETS_OUT=str(tmp_path / "ds2")))
    ds_config = again["manifest"]["config"]["dataset"]
    assert ds_config["preselection"] == ["trigger_any >= 0"] and ds_config["weights"]["background"] == "equal"
    assert ds_config["weights"]["signal"] == "equal"                 # the rest of dataset.weights is kept
    assert "background equal" in (tmp_path / "ds2" / "manifest.md").read_text()
    assert (tmp_path / "ds2" / "train.parquet").exists() and (tmp_path / "ds2" / "examine" / "report.md").exists()
