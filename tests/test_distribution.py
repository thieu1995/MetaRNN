"""Guard the typed public API and execute the documented Python snippets."""

import ast
import re
from pathlib import Path

import pytest

import metarnn


def test_release_metadata():
    import yaml

    metadata = yaml.safe_load(Path("CITATION.cff").read_text())
    assert metadata["version"] == metarnn.__version__
    assert metadata["license"] == "MIT" and "MIT License" in Path("LICENSE").read_text()
    assert metadata["url"].endswith("/v" + metarnn.__version__)
    config = yaml.safe_load(Path(".readthedocs.yaml").read_text())
    assert Path(config["mkdocs"]["configuration"]).is_file()
    assert Path(config["python"]["install"][0]["requirements"]).is_file()
    distribution = yaml.safe_load(Path(".github/workflows/release.yml").read_text())
    assert distribution["jobs"]["pypi"]["permissions"] == {"id-token": "write"}


def test_exported_names():
    module = ast.parse(Path("metarnn/__init__.pyi").read_text())
    documented = {node.name for node in module.body if isinstance(node, ast.ClassDef)}
    assert documented | {"RecurrentClassifier", "RecurrentRegressor"} == set(metarnn.ESTIMATORS)
    assert len(metarnn.ESTIMATORS) == 90
    assert set(metarnn.ESTIMATORS) <= set(metarnn.__all__)
    assert all(getattr(metarnn, k) is cls for k, cls in metarnn.ESTIMATORS.items())


@pytest.mark.slow
@pytest.mark.parametrize(
    "path",
    [
        Path("README.md"),
        *sorted(p for p in Path("docs").glob("*.md") if "```python" in p.read_text()),
    ],
)
def test_documentation(path):
    namespace = {}
    for source in re.findall(r"```python\n(.*?)```", path.read_text(), re.S):
        exec(compile(source, str(path), "exec"), namespace)
