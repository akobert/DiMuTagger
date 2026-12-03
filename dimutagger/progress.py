"""One-line progress for coffea's Dask runs.

coffea draws Dask progress with rich. In a Jupyter notebook that leaves frames
of earlier stages above the live bar, and the output jumps on every refresh.
``one_line`` swaps in a bar that shows only the current stage (preprocessing,
then processing) on one line, replaced in place. When a stage ends its last
line is printed ("Processing done: 2412/2412 chunk in 1:23:45"), so the
notebook keeps how long each stage took.

In a notebook the live line is an ipywidgets HTML widget. Updating a displayed
output in place (``display(..., display_id=True)``) shows nothing on
coffea-casa (JupyterLab 4.5 with jupyter-collaboration 4.3), while widgets do.
Without ipywidgets, a notebook gets a printed line at the start of a stage and
every PRINT_EVERY seconds. In a terminal it is one stdout line rewritten with
``\\r``. It covers coffea's Dask executor only; the iterative and futures
executors keep coffea's bars.
"""

import contextlib
import html
import re
import sys
import time

BAR_WIDTH = 30
PRINT_EVERY = 300.0    # seconds between printed lines in a notebook without ipywidgets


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
    """One progress line per stage: ``show`` replaces it, ``finish`` keeps its last version.

    `notebook`: None = inside a Jupyter kernel or not. The live line is an
    ipywidgets widget in a notebook ("widget"), printed lines in a notebook
    without ipywidgets ("print"), or stdout rewritten with \\r ("text").
    """

    def __init__(self, notebook=None):
        notebook = in_kernel() if notebook is None else notebook
        self.mode = ("widget" if _has_widgets() else "print") if notebook else "text"
        self._widget = None
        self._last = ""
        self._printed_at = None

    def start(self):
        """Begin a stage; displays the widget, so call it from the thread running the cell."""
        if self.mode == "widget" and self._widget is None:
            import ipywidgets
            from IPython.display import display

            self._widget = ipywidgets.HTML(value="")
            display(self._widget)

    def show(self, line):
        if line == self._last:
            return
        if self.mode == "widget":
            self.start()
            self._widget.value = '<pre style="margin: 0">%s</pre>' % html.escape(line)
        elif self.mode == "print":
            now = time.monotonic()
            if self._printed_at is None or now - self._printed_at >= PRINT_EVERY:
                print(line, flush=True)
                self._printed_at = now
        else:
            sys.stdout.write("\r" + line.ljust(len(self._last)))
            sys.stdout.flush()
        self._last = line

    def finish(self, line):
        """End the stage: `line` stays (printed; in a notebook the widget is removed)."""
        if self.mode == "text":
            sys.stdout.write("\r" + line.ljust(len(self._last)) + "\n")
            sys.stdout.flush()
        else:
            if self._widget is not None:
                self._widget.close()
                self._widget = None
            print(line, flush=True)
        self._last, self._printed_at = "", None

    def end(self):
        """Leaving the run: a stage that did not finish (e.g. interrupted) keeps its last line."""
        if self._last:
            self.finish(self._last)


def _has_widgets():
    try:
        import ipywidgets  # noqa: F401
    except ImportError:
        return False
    return True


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
            self.line.finish(text(self.stage, all - remaining, all, self.unit, self.elapsed, status))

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
