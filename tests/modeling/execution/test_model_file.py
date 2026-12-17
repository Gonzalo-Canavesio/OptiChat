import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cloudpickle
import pytest

from optichat.modeling.execution.model_file import run_model_file
from tests.modeling.helpers import WAIT_SECONDS


@pytest.fixture(autouse=True)
def restore_process(tmp_path, monkeypatch):
    """run_model_file changes the cwd, sys.path and sys.modules: start each test
    in tmp_path and undo those changes afterwards."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.chdir(tmp_path)
    modules_before = set(sys.modules)
    importlib.invalidate_caches()
    yield
    for name in set(sys.modules) - modules_before:
        del sys.modules[name]


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_returns_the_model_file_as_a_module(tmp_path):
    model_path = write(tmp_path / "model" / "model.py", "VALUE = 42\n")

    module = run_model_file(model_path)

    assert module.VALUE == 42
    assert module.__name__ == "loaded_model"
    assert module.__file__ == str(model_path)


def test_resolves_a_relative_path_as_a_string_against_the_cwd(tmp_path):
    write(tmp_path / "model" / "model.py", "VALUE = 'relative'\n")

    module = run_model_file("model/model.py")

    assert module.VALUE == "relative"
    assert os.getcwd() == str(tmp_path / "model")


def test_runs_the_model_from_its_own_directory(tmp_path):
    model_dir = tmp_path / "model"
    write(model_dir / "data.txt", "from the model directory")
    model_path = write(
        model_dir / "model.py",
        "import os\nCWD = os.getcwd()\nDATA = open('data.txt').read()\n",
    )

    module = run_model_file(model_path)

    assert module.CWD == str(model_dir)
    assert module.DATA == "from the model directory"
    assert os.getcwd() == str(model_dir)
    assert sys.path[0] == str(model_dir)


def test_rejects_a_file_that_is_not_python(tmp_path):
    model_path = write(tmp_path / "model" / "model.txt", "VALUE = 1\n")
    path_before = list(sys.path)

    with pytest.raises(ValueError) as error:
        run_model_file(model_path)

    assert str(error.value) == "Unsupported model file format: model.txt. Must be .py"
    assert os.getcwd() == str(tmp_path)
    assert sys.path == path_before


def test_raises_file_not_found_for_a_missing_model_file(tmp_path):
    model_path = tmp_path / "model" / "missing.py"
    path_before = list(sys.path)

    with pytest.raises(FileNotFoundError) as error:
        run_model_file(model_path)

    assert error.value.filename == str(model_path)
    assert os.getcwd() == str(tmp_path)
    assert sys.path == path_before


def test_propagates_what_the_model_file_raises(tmp_path):
    model_path = write(
        tmp_path / "model" / "model.py", "raise RuntimeError('broken model')\n"
    )

    with pytest.raises(RuntimeError, match="broken model"):
        run_model_file(model_path)


def test_removes_the_helpers_of_the_model_directory_from_sys_modules(tmp_path):
    model_dir = tmp_path / "model"
    write(model_dir / "helper_in_dir.py", "def double(x):\n    return 2 * x\n")
    write(model_dir / "helper_pkg" / "__init__.py", "NAME = 'pkg'\n")
    model_path = write(
        model_dir / "model.py",
        "import helper_in_dir, helper_pkg\n"
        "VALUE = helper_in_dir.double(21)\n"
        "NAME = helper_pkg.NAME\n",
    )

    module = run_model_file(model_path)

    assert (module.VALUE, module.NAME) == (42, "pkg")
    assert "helper_in_dir" not in sys.modules
    assert "helper_pkg" not in sys.modules


def test_removes_the_namespace_packages_of_the_model_directory_from_sys_modules(
    tmp_path,
):
    """A helper directory without __init__.py is a namespace package: it has
    no __file__, only the directories of its __path__."""
    model_dir = tmp_path / "model"
    write(model_dir / "helper_ns" / "helper.py", "VALUE = 'namespace'\n")
    model_path = write(
        model_dir / "model.py",
        "import helper_ns.helper\nVALUE = helper_ns.helper.VALUE\n",
    )

    module = run_model_file(model_path)

    assert module.VALUE == "namespace"
    assert "helper_ns" not in sys.modules
    assert "helper_ns.helper" not in sys.modules


def test_removes_the_helpers_of_the_model_directory_when_the_model_raises(tmp_path):
    model_dir = tmp_path / "model"
    write(model_dir / "helper_before_error.py", "VALUE = 1\n")
    model_path = write(
        model_dir / "model.py",
        "import helper_before_error\nraise RuntimeError('broken model')\n",
    )

    with pytest.raises(RuntimeError, match="broken model"):
        run_model_file(model_path)

    assert "helper_before_error" not in sys.modules


def test_keeps_modules_from_outside_the_model_directory(tmp_path):
    """A directory that only shares the model directory's name as a prefix
    (model_extra next to model) is outside it."""
    model_dir = tmp_path / "model"
    write(tmp_path / "model_extra" / "helper_outside.py", "VALUE = 'outside'\n")
    model_path = write(
        model_dir / "model.py",
        "import sys\n"
        f"sys.path.append({str(tmp_path / 'model_extra')!r})\n"
        "import helper_outside\n"
        "VALUE = helper_outside.VALUE\n",
    )

    module = run_model_file(model_path)

    assert module.VALUE == "outside"
    assert "helper_outside" in sys.modules


@pytest.mark.parametrize(
    ("helper_file", "helper_module"),
    [
        ("helper_rule.py", "helper_rule"),
        ("helper_ns/rule.py", "helper_ns.rule"),
    ],
    ids=["module", "namespace-package"],
)
def test_pickled_functions_load_without_the_model_files(
    tmp_path, helper_file, helper_module
):
    """Functions of the model, and of the helpers it imports from its
    directory, are pickled by value: another process loads them after the
    model directory is gone. That includes a helper package without
    __init__.py that the rule reaches through the package itself."""
    model_dir = tmp_path / "model"
    write(model_dir / helper_file, "def double(x):\n    return 2 * x\n")
    model_path = write(
        model_dir / "model.py",
        f"import {helper_module}\n"
        "OFFSET = 1\n"
        "def rule(x):\n"
        f"    return {helper_module}.double(x) + OFFSET\n",
    )
    pickled = cloudpickle.dumps(run_model_file(model_path).rule)
    os.chdir(tmp_path)
    shutil.rmtree(model_dir)

    loaded = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import pickle, sys\nprint(pickle.load(sys.stdin.buffer)(20))",
        ],
        input=pickled,
        capture_output=True,
        cwd=tmp_path,
        timeout=WAIT_SECONDS,
    )

    assert loaded.stderr == b""
    assert loaded.returncode == 0
    assert loaded.stdout == b"41\n"
