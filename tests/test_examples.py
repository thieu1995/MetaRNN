import runpy
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.parametrize("file", sorted(Path("examples").rglob("*.py")), ids=lambda p: p.as_posix())
def test_example(file, capsys):
    runpy.run_path(str(file), run_name="__main__")
    assert capsys.readouterr().out.strip()
