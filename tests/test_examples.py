import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_scoped_search_output_matches_readme(capsys):
    runpy.run_path(str(ROOT / "examples" / "scoped_search.py"), run_name="__main__")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"\$ python examples/scoped_search\.py\n(.*?)```", readme, re.S)
    assert block, "README block for examples/scoped_search.py not found"
    assert capsys.readouterr().out == block.group(1)
