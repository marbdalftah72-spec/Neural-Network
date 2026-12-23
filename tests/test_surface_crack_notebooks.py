"""Structure checks for the surface-crack team notebooks (standard library only)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "surface_crack_teams"
EXPECTED = {
    "01_Data_and_Preprocessing.ipynb",
    "02_Model1_FFNN.ipynb",
    "03_Model2_RNN.ipynb",
    "04_Model3_Custom_CNN.ipynb",
    "05_Model4_Pretrained_CNN.ipynb",
}


def test_all_five_notebooks_present():
    assert {p.name for p in NB_DIR.glob("*.ipynb")} == EXPECTED


def test_notebooks_are_valid_nbformat_with_code():
    for path in NB_DIR.glob("*.ipynb"):
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4, path.name
        assert any(c.get("cell_type") == "code" for c in nb.get("cells", [])), path.name


def test_no_embedded_credentials():
    pattern = re.compile(r"(api[_-]?key|password|secret|token)\s*=\s*['\"][^'\"]{8,}['\"]", re.I)
    for path in NB_DIR.glob("*.ipynb"):
        assert not pattern.search(path.read_text(encoding="utf-8")), path.name
