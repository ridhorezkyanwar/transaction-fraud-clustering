"""Artifact integrity checks for the transaction clustering prototype.

The notebooks are not re-executed in CI (that would need scikit-learn,
yellowbrick and the full pipeline). Instead these tests verify that the
committed artifacts stay consistent with the README and with one another,
which catches broken notebooks, corrupted files, and documentation drift.

Known quirk documented in the README: the model files use a `.h5` extension
but were written with `joblib.dump`, so they are Python pickles, not HDF5.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CLUSTERING_NB = "[Clustering]_Submission_Akhir_BMLP_Ridho_Rezky_Anwar.ipynb"
CLASSIFICATION_NB = "[Klasifikasi]_Submission_Akhir_BMLP_Ridho_Rezky_Anwar.ipynb"
DATASETS = ("data_clustering.csv", "data_clustering_inverse.csv")
MODELS = (
    "PCA_model_clustering.h5",
    "decision_tree_model.h5",
    "model_clustering.h5",
    "tuning_classification.h5",
)
EXPECTED_COLUMNS = [
    "TransactionAmount",
    "TransactionType",
    "Location",
    "Channel",
    "CustomerAge",
    "CustomerOccupation",
    "TransactionDuration",
    "LoginAttempts",
    "AccountBalance",
    "CustomerAgeGroup",
    "Target",
]
EXPECTED_ROWS = 1945
EXPECTED_TARGETS = {"0", "1", "2"}
PICKLE_PROTOCOL_MARKER = 0x80


def read_notebook(name: str) -> dict:
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def notebook_code(notebook: dict) -> str:
    return "\n".join(
        "".join(cell.get("source") or [])
        for cell in notebook.get("cells") or []
        if cell.get("cell_type") == "code"
    )


def read_rows(name: str) -> list[list[str]]:
    text = (ROOT / name).read_text(encoding="utf-8").strip()
    return [line.split(",") for line in text.splitlines()]


class ArtifactTest(unittest.TestCase):
    def test_documented_files_exist(self) -> None:
        for name in (CLUSTERING_NB, CLASSIFICATION_NB, *DATASETS, *MODELS, "README.md", "LICENSE"):
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file(), f"{name} is missing")

    def test_notebooks_are_valid_and_error_free(self) -> None:
        for name in (CLUSTERING_NB, CLASSIFICATION_NB):
            with self.subTest(notebook=name):
                notebook = read_notebook(name)
                self.assertEqual(notebook.get("nbformat"), 4)
                cells = notebook.get("cells") or []
                self.assertGreater(len(cells), 0, "notebook has no cells")
                code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
                self.assertGreater(len(code_cells), 0, "notebook has no code cells")
                errors = [
                    output
                    for cell in code_cells
                    for output in (cell.get("outputs") or [])
                    if output.get("output_type") == "error"
                ]
                self.assertEqual(errors, [], "notebook contains committed error outputs")

    def test_datasets_share_schema_and_size(self) -> None:
        first = read_rows(DATASETS[0])
        second = read_rows(DATASETS[1])
        self.assertEqual(first[0], EXPECTED_COLUMNS)
        self.assertEqual(second[0], EXPECTED_COLUMNS)
        self.assertEqual(len(first) - 1, EXPECTED_ROWS)
        self.assertEqual(len(second) - 1, EXPECTED_ROWS)

    def test_datasets_have_no_empty_cells(self) -> None:
        for name in DATASETS:
            with self.subTest(dataset=name):
                rows = read_rows(name)
                empties = [
                    (index, column)
                    for index, row in enumerate(rows[1:], start=2)
                    for column, value in enumerate(row)
                    if value == ""
                ]
                self.assertEqual(empties, [], f"empty cells in {name}: {empties[:5]}")

    def test_target_column_matches_cluster_labels(self) -> None:
        for name in DATASETS:
            with self.subTest(dataset=name):
                rows = read_rows(name)
                target = {row[EXPECTED_COLUMNS.index("Target")] for row in rows[1:]}
                self.assertEqual(target, EXPECTED_TARGETS)

    def test_models_are_joblib_pickles(self) -> None:
        for name in MODELS:
            with self.subTest(model=name):
                head = (ROOT / name).read_bytes()[:256]
                self.assertEqual(head[0], PICKLE_PROTOCOL_MARKER, f"{name} is not a pickle")
                self.assertIn(b"sklearn", head, f"{name} does not look like a scikit-learn model")

    def test_notebooks_save_the_committed_models_with_joblib(self) -> None:
        code = notebook_code(read_notebook(CLUSTERING_NB)) + "\n" + notebook_code(
            read_notebook(CLASSIFICATION_NB)
        )
        for name in MODELS:
            with self.subTest(model=name):
                self.assertIn("joblib.dump", code)
                self.assertIn(name, code, f"no notebook cell saves {name}")

    def test_readme_lists_every_artifact(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for name in (CLUSTERING_NB, CLASSIFICATION_NB, *DATASETS, *MODELS):
            with self.subTest(name=name):
                self.assertIn(name, readme, f"README does not mention {name}")
        self.assertIn("joblib", readme, "README must document the pickle/.h5 mismatch")


if __name__ == "__main__":
    unittest.main()
