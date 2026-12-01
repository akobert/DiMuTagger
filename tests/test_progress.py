"""progress: the one-line Dask progress (text, terminal and notebook output, patching coffea).

The Dask run itself, with the line on stdout, is in test_executors.test_dask_local_cluster.
"""

import types

import pytest

from dimutagger import progress


def test_text():
    assert progress.text("Processing", 3, 10, "chunk", 65.7) == (
        "Processing  3/10 chunk  [#########.....................]   30%  0:01:05")
    assert progress.text("Processing", 0, 0, "chunk", 0).endswith("[" + "#" * 30 + "]  100%  0:00:00")
    assert progress.text("Preprocessing", 18, 18, "file", 3725, "finished") == (
        "Preprocessing done: 18/18 file in 1:02:05")
    assert progress.text("Processing", 4, 10, "chunk", 12, "error") == (
        "Processing failed after 0:00:12 (4/10 chunk done)")


def test_line_terminal(capsys):
    line = progress.Line(notebook=False)
    line.show("Processing  1/4 chunk")
    line.show("Processing  1/4 chunk")            # unchanged: not written again
    line.show("Processing done")
    line.end()
    assert capsys.readouterr().out == "\rProcessing  1/4 chunk\rProcessing done      \n"


def test_line_notebook(monkeypatch):
    """In a notebook: one display, created once, then replaced (no new outputs)."""
    import IPython.display

    shown = []

    class Handle:
        def update(self, obj):
            shown[0] = obj.data

    def display(obj, display_id=False):
        assert display_id is True
        shown.append(obj.data)
        return Handle()

    monkeypatch.setattr(IPython.display, "display", display)
    monkeypatch.setattr(IPython.display, "Pretty", lambda data: types.SimpleNamespace(data=data))
    line = progress.Line(notebook=True)
    line.start()
    line.show("Preprocessing  1/2 file")
    line.show("Processing  3/4 chunk")
    line.end()
    assert shown == ["Processing  3/4 chunk"]


def test_one_line_restores_coffea():
    from coffea.processor import _dask

    original = _dask.progress
    with pytest.raises(RuntimeError):
        with progress.one_line(notebook=False):
            assert _dask.progress is not original
            raise RuntimeError("run failed")
    assert _dask.progress is original
    assert not progress.in_kernel()
