"""progress: the one-line Dask progress (text, terminal, widget and printed output, patching coffea).

The Dask run itself, with the line on stdout, is in test_executors.test_dask_local_cluster.
"""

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
    assert line.mode == "text"
    line.show("Processing  1/4 chunk")
    line.show("Processing  1/4 chunk")            # unchanged: not written again
    line.finish("Processing done")
    line.show("Next  0/1")
    line.end()                                      # a stage that did not finish keeps its last line
    assert capsys.readouterr().out == "\rProcessing  1/4 chunk\rProcessing done      \n\rNext  0/1\rNext  0/1\n"


def test_line_notebook(monkeypatch, capsys):
    """In a notebook: a widget per stage, its value replaced; when the stage ends it goes and its line is printed."""
    pytest.importorskip("ipywidgets")
    import IPython.display

    shown = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    line = progress.Line(notebook=True)
    assert line.mode == "widget"
    line.start()
    line.show("Preprocessing  1/2 file")
    line.show("Preprocessing  2/2 <file>")
    assert len(shown) == 1 and shown[0].value == '<pre style="margin: 0">Preprocessing  2/2 &lt;file&gt;</pre>'
    line.finish("Preprocessing done")
    assert shown[0].comm is None                    # closed
    line.start()
    line.show("Processing  3/4 chunk")
    line.end()
    assert len(shown) == 2 and shown[1].comm is None
    assert capsys.readouterr().out == "Preprocessing done\nProcessing  3/4 chunk\n"


def test_line_notebook_without_widgets(monkeypatch, capsys):
    """No ipywidgets: printed lines at the start of a stage, every PRINT_EVERY seconds, and at its end."""
    clock = iter([0.0, 10.0, progress.PRINT_EVERY + 1])
    monkeypatch.setattr(progress, "_has_widgets", lambda: False)
    monkeypatch.setattr(progress.time, "monotonic", lambda: next(clock))
    line = progress.Line(notebook=True)
    assert line.mode == "print"
    line.start()
    for text in ("Processing  1/9", "Processing  2/9", "Processing  3/9"):
        line.show(text)
    line.finish("Processing done")
    assert capsys.readouterr().out == "Processing  1/9\nProcessing  3/9\nProcessing done\n"


def test_one_line_restores_coffea():
    from coffea.processor import _dask

    original = _dask.progress
    with pytest.raises(RuntimeError):
        with progress.one_line(notebook=False):
            assert _dask.progress is not original
            raise RuntimeError("run failed")
    assert _dask.progress is original
    assert not progress.in_kernel()
