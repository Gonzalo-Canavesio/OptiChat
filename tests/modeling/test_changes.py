import os
import traceback

import pytest
from pydantic import ValidationError

from optichat.modeling.execution import changes
from optichat.modeling.execution.changes import (
    CODE_FILE_NAME,
    MAX_CODE_CHARACTERS,
    CodeChange,
    invalid_change_message,
    run_code,
)
from optichat.modeling.execution.child import looks_secret


class Model:
    def __init__(self, value: int = 0):
        self.value = value


def change(code: str, description: str = "Change the value.") -> CodeChange:
    return CodeChange(description=description, code=code)


def message_of(**fields) -> str:
    with pytest.raises(ValidationError) as caught:
        CodeChange(**fields)
    return invalid_change_message(caught.value)


@pytest.fixture(autouse=True)
def environ(monkeypatch):
    """os.environ is restored after every test, including the variables that
    run_code deletes, so no test leaks the deletion into the rest of the run."""
    for name, value in list(os.environ.items()):
        if looks_secret(name):
            monkeypatch.setenv(name, value)
    return monkeypatch


def test_code_change_is_frozen():
    code_change = change("model.value = 1")
    with pytest.raises(ValidationError):
        code_change.code = "model.value = 2"
    assert code_change.code == "model.value = 1"


def test_code_change_rejects_extra_fields():
    assert (
        message_of(description="d", code="x = 1", extra=1)
        == "extra: Extra inputs are not permitted."
    )


def test_code_change_round_trips_through_json():
    code_change = change("model.value = 1")
    assert CodeChange.model_validate_json(code_change.model_dump_json()) == code_change


@pytest.mark.parametrize("description", ["", " ", "\n\t  "])
def test_blank_description_is_rejected(description: str):
    assert (
        message_of(description=description, code="x = 1")
        == "The description is empty: say in one line what the code changes."
    )


@pytest.mark.parametrize("code", ["", " ", "\n\t  "])
def test_blank_code_is_rejected(code: str):
    assert message_of(description="d", code=code) == "The code is empty."


def test_code_of_the_maximum_length_is_accepted():
    code = "x = 1\n" + "#" * (MAX_CODE_CHARACTERS - 6)
    assert len(code) == MAX_CODE_CHARACTERS
    assert change(code).code == code


def test_the_maximum_counts_characters_not_bytes():
    code = "x = 1\n#" + "ñ" * (MAX_CODE_CHARACTERS - 7)
    assert len(code) == MAX_CODE_CHARACTERS
    assert len(code.encode()) > MAX_CODE_CHARACTERS
    assert change(code).code == code


def test_code_longer_than_the_maximum_is_rejected():
    code = "x = 1\n" + "#" * (MAX_CODE_CHARACTERS - 5)
    assert message_of(description="d", code=code) == (
        f"The code has {MAX_CODE_CHARACTERS + 1} characters, more than the "
        f"{MAX_CODE_CHARACTERS} allowed."
    )


def test_code_with_a_syntax_error_names_the_error_and_its_line():
    message = message_of(description="d", code="x = 1\nif x\n    x = 2\n")
    assert message.startswith("The code is not valid Python: ")
    assert message.endswith(" (line 2).")


def test_syntax_error_without_a_line_leaves_the_line_out():
    assert message_of(description="d", code="x = 1\x00") == (
        "The code is not valid Python: source code string cannot contain null bytes."
    )


def test_code_too_complex_to_parse_names_the_error_type():
    code = "-" * (MAX_CODE_CHARACTERS - 1) + "1"
    assert message_of(description="d", code=code) == (
        "The code is not valid Python: MemoryError: Parser stack overflowed - "
        "Python source too complex to parse."
    )


def test_code_with_a_lone_surrogate_names_the_error_type():
    assert message_of(description="d", code="x = '\ud800'") == (
        "The code is not valid Python: UnicodeEncodeError: 'utf-8' codec can't "
        "encode character '\\ud800' in position 5: surrogates not allowed."
    )


def test_recursion_error_while_compiling_names_its_type(monkeypatch):
    def failing_compile(*args, **kwargs):
        raise RecursionError("too deep")

    monkeypatch.setattr(changes, "compile", failing_compile, raising=False)
    assert message_of(description="d", code="x = 1") == (
        "The code is not valid Python: RecursionError: too deep."
    )


def test_code_must_be_a_string():
    assert (
        message_of(description="d", code=1) == "code: Input should be a valid string."
    )


def test_missing_fields_are_reported():
    assert message_of() == "description: Field required. code: Field required."


def test_every_error_is_reported_in_order():
    assert message_of(description="", code="") == (
        "The description is empty: say in one line what the code changes. "
        "The code is empty."
    )


def test_own_and_pydantic_errors_are_reported_together():
    assert message_of(description=" ", code=None) == (
        "The description is empty: say in one line what the code changes. "
        "code: Input should be a valid string."
    )


def test_change_in_place_returns_the_same_model():
    model = Model()
    result = run_code(model, change("model.value = 7"), Model, "test model")
    assert result is model
    assert model.value == 7


def test_rebinding_model_returns_the_new_model():
    model = Model(1)
    result = run_code(
        model,
        change("model = Model(model.value + 1)"),
        Model,
        "test model",
        Model=Model,
    )
    assert result is not model
    assert result.value == 2
    assert model.value == 1


def test_names_are_globals_of_the_code():
    model = Model()
    run_code(model, change("model.value = offset * 2"), Model, "test model", offset=5)
    assert model.value == 10


def test_code_runs_with_its_own_module_name():
    model = Model()
    run_code(model, change("model.value = __name__"), Model, "test model")
    assert model.value == "optichat_change"


def test_names_cannot_replace_the_module_name():
    model = Model()
    run_code(
        model,
        change("model.value = __name__"),
        Model,
        "test model",
        __name__="__main__",
    )
    assert model.value == "optichat_change"


def test_code_does_not_see_the_caller_globals():
    with pytest.raises(NameError):
        run_code(Model(), change("model.value = run_code"), Model, "test model")


def test_secret_environment_variables_are_removed(environ):
    environ.setenv("OPTICHAT_TEST_API_KEY", "key")
    environ.setenv("optichat_test_token", "token")
    environ.setenv("OPTICHAT_TEST_PLAIN", "plain")
    model = Model()
    code = (
        "import os\n"
        "model.value = sorted(n for n in os.environ if n.startswith(("
        "'OPTICHAT_TEST', 'optichat_test')))"
    )
    run_code(model, change(code), Model, "test model")
    assert model.value == ["OPTICHAT_TEST_PLAIN"]
    assert not any(looks_secret(name) for name in os.environ)
    assert os.environ["OPTICHAT_TEST_PLAIN"] == "plain"


def test_secret_environment_variables_are_removed_when_the_code_fails(environ):
    environ.setenv("OPTICHAT_TEST_API_KEY", "key")
    with pytest.raises(ZeroDivisionError):
        run_code(Model(), change("model.value = 1 / 0"), Model, "test model")
    assert "OPTICHAT_TEST_API_KEY" not in os.environ


@pytest.mark.parametrize(
    ("exit_call", "shown_call"),
    [
        ("import sys; sys.exit(3)", "exit(3)"),
        ("raise SystemExit('bye')", "exit('bye')"),
        ("raise SystemExit", "exit()"),
    ],
)
def test_exit_becomes_a_runtime_error(exit_call: str, shown_call: str):
    with pytest.raises(RuntimeError) as caught:
        run_code(Model(), change(exit_call), Model, "test model")
    assert str(caught.value) == (
        f"the code called {shown_call}; it must only change `model`, not end the "
        "process."
    )
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__


def test_exit_error_keeps_the_traceback_of_the_code():
    with pytest.raises(RuntimeError) as caught:
        run_code(Model(), change("x = 1\nraise SystemExit(0)"), Model, "test model")
    frames = traceback.extract_tb(caught.value.__traceback__)
    assert (frames[-1].filename, frames[-1].lineno) == (CODE_FILE_NAME, 2)


def test_errors_of_the_code_propagate_with_its_line():
    with pytest.raises(ZeroDivisionError) as caught:
        run_code(Model(), change("x = 1\nmodel.value = 1 / 0"), Model, "test model")
    frames = traceback.extract_tb(caught.value.__traceback__)
    assert (frames[-1].filename, frames[-1].lineno) == (CODE_FILE_NAME, 2)


def test_model_rebound_to_another_type_is_rejected():
    with pytest.raises(TypeError) as caught:
        run_code(Model(), change("model = 1"), Model, "test model")
    assert str(caught.value) == (
        "after the code, `model` is of type int, not the test model to solve."
    )


def test_deleted_model_is_rejected():
    with pytest.raises(TypeError) as caught:
        run_code(Model(), change("del model"), Model, "test model")
    assert str(caught.value) == (
        "the code deleted `model`; it must leave the test model to solve in it."
    )


def test_subclass_of_the_model_class_is_accepted():
    class Special(Model):
        pass

    result = run_code(
        Model(), change("model = Special(4)"), Model, "test model", Special=Special
    )
    assert isinstance(result, Special)
    assert result.value == 4
