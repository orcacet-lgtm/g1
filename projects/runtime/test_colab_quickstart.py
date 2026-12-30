import ast
import json
import unittest
from pathlib import Path


class ColabQuickstartTests(unittest.TestCase):
    def test_notebook_is_valid_json_and_code_cells_are_python(self):
        path = Path(__file__).with_name("G1_Runtime_Quickstart.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for index, cell in enumerate(code_cells):
            source = cell.get("source", [])
            source_text = "".join(source) if isinstance(source, list) else source
            with self.subTest(cell=index):
                ast.parse(source_text, filename=f"notebook-cell-{index}")


    def test_paired_evaluation_notebook_is_valid_python(self):
        path = Path(__file__).with_name("G1_Runtime_Paired_Evaluation.ipynb")
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 3)
        for index, cell in enumerate(code_cells):
            source = cell.get("source", [])
            source_text = "".join(source) if isinstance(source, list) else source
            with self.subTest(cell=index):
                ast.parse(source_text, filename=f"paired-evaluation-cell-{index}")

    def test_training_notebook_persists_adapter_to_drive(self):
        path = Path(__file__).parents[1] / "g1" / "notebooks" / "G1_Colab.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("drive.mount('/content/drive')", source)
        self.assertIn("G1_HOME = Path('/content/drive/MyDrive/G1_Runtime')", source)
        self.assertIn("OUT = G1_HOME / 'g1_output'", source)

if __name__ == "__main__":
    unittest.main()
