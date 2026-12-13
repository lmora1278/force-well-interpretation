"""Final reporting reproduces immutable aggregates without opening the holdout."""

import hashlib
import json
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient

ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "reports/final_v2"
NOTEBOOK = ROOT / "notebooks/09-final-evaluation.ipynb"


def test_final_aggregate_integrity_and_population_accounting():
    manifest = json.loads((SOURCE / "MANIFEST.json").read_text())
    for name, digest in manifest["files_sha256"].items():
        assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest
    report = json.loads((SOURCE / "report.json").read_text())
    metrics = pd.read_csv(SOURCE / "metrics.csv")
    assert report["final_test_scored"] and report["protocol_id"] == "expanded-v2"
    assert report["training_revision"] == report["evaluation_revision"]
    for coverage in report["coverage"]:
        assert (
            coverage["eligible_rows"] + coverage["excluded_rows"]
            == coverage["raw_rows"]
        )
        assert (
            coverage["scored_rows"] + coverage["sampling_omitted_rows"]
            == coverage["eligible_rows"]
        )
        assert (
            coverage["supported_rows"] + coverage["unsupported_rows"]
            == coverage["scored_rows"]
        )
        task = metrics[metrics.task == coverage["task"]]
        assert (
            task.loc[task.kind == "pooled", "rows"] == coverage["scored_rows"]
        ).all()
        for _, model in task.groupby("model"):
            assert (
                model.loc[model.kind == "well", "rows"].sum() == coverage["scored_rows"]
            )
            assert (
                model.loc[model.kind == "rock", "rows"].sum() == coverage["scored_rows"]
            )
    classification = metrics.query("task == 'classification' and kind == 'pooled'")
    assert (
        classification[["tn", "fp", "fn", "tp"]].sum(axis=1) == classification.rows
    ).all()
    assert len(classification) == 5
    assert len(metrics.query("task == 'regression' and kind == 'pooled'")) == 7


def test_final_notebook_structure_and_read_only_analysis():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    markdown = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
    code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    for section in (
        "Investigation contract",
        "Data provenance",
        "failure analysis",
        "Conclusion",
    ):
        assert section in markdown
    for forbidden in ("force_evaluate", "force_final", ".fit(", "load_project_dataset"):
        assert forbidden not in code
    assert all(
        not c.outputs and c.execution_count is None
        for c in notebook.cells
        if c.cell_type == "code"
    )


def test_final_reporting_notebook_executes_without_field_archive():
    # Only committed aggregate files are accessed; unlike field notebooks this
    # check is deliberately not skipped in a clean CI checkout without raw logs.
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="dsm-project",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    assert all(
        c.execution_count is not None for c in notebook.cells if c.cell_type == "code"
    )
    destination = ROOT / "artifacts/final_reporting/09-final-evaluation.executed.ipynb"
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, destination)
