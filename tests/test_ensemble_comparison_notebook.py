"""Case-study structure and full local-data execution checks."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).parents[1]
NOTEBOOK = ROOT / "notebooks/07-regression-ensembles.ipynb"


def test_ensemble_notebook_contract():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for section in (
        "Investigation contract",
        "Data provenance",
        "Purposeful exploration",
        "Mathematical models",
        "Failure analysis",
        "Conclusion",
    ):
        assert section in markdown
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "dsm_project.experiments.force_ensembles" in code
    assert "train_test_split" not in code
    assert all(
        not c.outputs and c.execution_count is None
        for c in nb.cells
        if c.cell_type == "code"
    )


@pytest.mark.skipif(
    not (ROOT / "data/local/force-train.zip").is_file(),
    reason="Requires audited local FORCE archive",
)
def test_ensemble_notebook_clean_kernel():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(
        nb,
        timeout=300,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    assert all(c.execution_count is not None for c in nb.cells if c.cell_type == "code")
    destination = (
        ROOT / "artifacts/force_ensembles/07-regression-ensembles.executed.ipynb"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, destination)
