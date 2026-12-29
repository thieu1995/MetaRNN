import runpy
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.parametrize("file", sorted(Path("examples").glob("*.py")))
def test_example(file, capsys):
    runpy.run_path(str(file), run_name="__main__")
    assert capsys.readouterr().out.strip()
