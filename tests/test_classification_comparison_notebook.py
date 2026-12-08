"""Verify the comparative investigation and execute with the local FORCE archive."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).parents[1]
NOTEBOOK = ROOT / "notebooks/06-classification-comparison.ipynb"


def test_comparison_notebook_contract():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    markdown = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    for section in (
        "Investigation contract",
        "Data provenance",
        "Purposeful exploration",
        "Mathematical models",
        "Failure analysis",
        "Conclusion",
    ):
        assert section in markdown
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    assert "dsm_project.experiments.force_classification" in code
    assert "train_test_split" not in code
    assert all(
        not c.outputs and c.execution_count is None
        for c in notebook.cells
        if c.cell_type == "code"
    )


@pytest.mark.skipif(
    not (ROOT / "data/local/force-train.zip").is_file(),
    reason="Full integration requires the audited local FORCE archive",
)
def test_comparison_notebook_clean_kernel():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(
        notebook,
        timeout=300,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    assert all(
        c.execution_count is not None for c in notebook.cells if c.cell_type == "code"
    )
    destination = (
        ROOT
        / "artifacts/force_classification/06-classification-comparison.executed.ipynb"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, destination)
