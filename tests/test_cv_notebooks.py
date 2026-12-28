"""The CV notebooks run on the committed results, and no ultrasound image is saved in them."""

import contextlib
import io
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "notebooks" / "cv"
OPENS_AN_IMAGE = re.compile(r"Image\.open|imread|imdecode|read_rgb|read_bgr|load_rgb|drive\.mount")


def code_cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [("".join(c["source"]), c["outputs"]) for c in notebook["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("path", sorted(FOLDER.rglob("*.ipynb")), ids=lambda p: p.stem)
def test_a_notebook_that_opens_images_saves_none(path):
    cells = code_cells(path)
    pictures = sum(mime.startswith("image/") for _, outputs in cells for o in outputs for mime in o.get("data", {}))
    opens = [source for source, _ in cells if OPENS_AN_IMAGE.search(source)]
    assert not (pictures and opens), f"{path.name} opens image files, so its pictures may be ultrasound images: clear its outputs"


@pytest.mark.parametrize("path", sorted(FOLDER.glob("0*.ipynb")), ids=lambda p: p.stem)
def test_runs_on_the_committed_results(path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    monkeypatch.chdir(FOLDER)

    names = {"display": lambda *things: [thing.to_html() if hasattr(thing, "to_html") else str(thing) for thing in things]}
    for source, outputs in code_cells(path):
        source = source.replace("from IPython.display import display\n", "")  # IPython is not installed with the package
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(source, path.name, "exec"), names)
        saved = "".join("".join(o["text"]) for o in outputs if o["output_type"] == "stream" and o["name"] == "stdout")
        assert printed.getvalue() == saved, f"{path.name} shows old results: run it again and commit it"


def test_the_colab_jobs_exist():
    cells = code_cells(FOLDER / "run_on_colab.ipynb")
    names = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cells[0][0], names)
    assert names["JOB"] in names["JOBS"]
    for command in names["JOBS"].values():
        for part in command.split():
            assert (ROOT / part).is_file(), part
    assert not any(outputs for _, outputs in cells), "clear the outputs of run_on_colab.ipynb before committing it"
