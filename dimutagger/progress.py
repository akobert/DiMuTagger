"""One-line progress for coffea's Dask runs.

coffea draws Dask progress with rich. In a Jupyter notebook that leaves frames
of earlier stages above the live bar, and the output jumps on every refresh.
``one_line`` swaps in a bar that shows only the current stage (preprocessing,
then processing) on one line, replaced in place: an IPython display in a
notebook, a carriage-return line elsewhere. It covers coffea's Dask executor
only; the iterative and futures executors keep coffea's bars.
"""

import contextlib
import re
import sys

BAR_WIDTH = 30


def in_kernel():
    """True inside a Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def text(stage, done, total, unit, elapsed, status=None):
    """The progress line, e.g. ``Processing  12/37 chunk  [###.......]  32%  0:01:05``."""
    seconds = int(elapsed)
    clock = "%d:%02d:%02d" % (seconds // 3600, seconds % 3600 // 60, seconds % 60)
    if status == "error":
        return "%s failed after %s (%d/%d %s done)" % (stage, clock, done, total, unit)
    if status == "finished":
        return "%s done: %d/%d %s in %s" % (stage, done, total, unit, clock)
    frac = done / total if total else 1.0
    filled = int(round(BAR_WIDTH * frac))
    return "%s  %d/%d %s  [%s%s]  %3d%%  %s" % (stage, done, total, unit, "#" * filled,
                                                "." * (BAR_WIDTH - filled), int(100 * frac), clock)


class Line:
    """One line of text replaced in place: an IPython display in a notebook, else stdout with \\r."""

    def __init__(self, notebook=None):
        self.notebook = in_kernel() if notebook is None else notebook
        self._handle = None
        self._last = ""

    def start(self):
        """Create the notebook display; called from the thread running the cell."""
        if self.notebook and self._handle is None:
            from IPython.display import Pretty, display

            self._handle = display(Pretty(""), display_id=True)

    def show(self, line):
        if line == self._last:
            return
        if self.notebook:
            from IPython.display import Pretty

            self.start()
            self._handle.update(Pretty(line))
        else:
            sys.stdout.write("\r" + line.ljust(len(self._last)))
            sys.stdout.flush()
        self._last = line

    def end(self):
        if not self.notebook and self._last:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _bar_class():
    from distributed.diagnostics.progressbar import TextProgressBar

    class OneLineBar(TextProgressBar):
        """distributed's text bar (same scheduler feed as coffea's), drawn on a Line."""

        def __init__(self, keys, line, stage, unit, complete=True, interval="500ms"):
            super().__init__(keys, interval=interval, complete=complete, start=False)
            self.line, self.stage, self.unit = line, stage, unit
            self._loop_runner.run_sync(self.listen)

        def _draw_bar(self, remaining, all, **kwargs):
            self.line.show(text(self.stage, all - remaining, all, self.unit, self.elapsed))

        def _draw_stop(self, remaining, all, status, **kwargs):
            self.line.show(text(self.stage, all - remaining, all, self.unit, self.elapsed, status))

    return OneLineBar


@contextlib.contextmanager
def one_line(notebook=None):
    """Within the block, coffea's Dask executor reports progress on one ``Line``.

    coffea's DaskExecutor imports ``coffea.processor._dask.progress`` each time
    it runs, so replacing that function here is enough; it is put back on exit.
    With a coffea that has no such function, its own bars are kept.
    """
    try:
        from coffea.processor import _dask
    except ImportError:
        _dask = None
    original = getattr(_dask, "progress", None)
    if original is None:
        yield None
        return
    line = Line(notebook)
    bar_class = _bar_class()

    def progress(*futures, complete=True, **kwargs):
        if "multi" in kwargs or "group_by" in kwargs:
            return original(*futures, complete=complete, **kwargs)
        from distributed.client import futures_of

        futures = futures_of(futures)
        stage = re.sub(r"\[[^\]]*\]", "", str(kwargs.get("description", "Processing"))).strip()
        line.start()
        bar_class(futures, line, stage, kwargs.get("unit", "tasks"), complete=complete)

    _dask.progress = progress
    try:
        yield line
    finally:
        _dask.progress = original
        line.end()
