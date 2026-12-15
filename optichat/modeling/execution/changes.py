import os

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from pydantic_core import PydanticCustomError

from optichat.modeling.execution.child import looks_secret

MAX_CODE_CHARACTERS = 20_000

CODE_FILE_NAME = "<change>"

_INVALID = "invalid_change"


class CodeChange(BaseModel):
    """The change that creates a version from its parent, as Python written for
    the model's language.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str
    code: str

    @field_validator("description")
    @classmethod
    def _description_is_not_blank(cls, description: str) -> str:
        if not description.strip():
            raise _invalid(
                "The description is empty: say in one line what the code changes."
            )
        return description

    @field_validator("code")
    @classmethod
    def _code_compiles(cls, code: str) -> str:
        if not code.strip():
            raise _invalid("The code is empty.")
        if len(code) > MAX_CODE_CHARACTERS:
            raise _invalid(
                f"The code has {len(code)} characters, more than the "
                f"{MAX_CODE_CHARACTERS} allowed."
            )
        try:
            compile(code, CODE_FILE_NAME, "exec", dont_inherit=True)
        except SyntaxError as e:
            line = "" if e.lineno is None else f" (line {e.lineno})"
            raise _invalid(f"The code is not valid Python: {e.msg}{line}.")
        except (ValueError, RecursionError, MemoryError) as e:
            raise _invalid(f"The code is not valid Python: {type(e).__name__}: {e}.")
        return code


def _invalid(reason: str) -> PydanticCustomError:
    return PydanticCustomError(_INVALID, "{reason}", {"reason": reason})


def invalid_change_message(error: ValidationError) -> str:
    return " ".join(
        detail["msg"]
        if detail["type"] == _INVALID
        else f"{'.'.join(map(str, detail['loc']))}: {detail['msg']}."
        for detail in error.errors()
    )


def run_code[M](
    model: M, change: CodeChange, model_class: type[M], description: str, **names
) -> M:
    """Run `change`'s code with `model` and `names` as its globals,
    and return what it leaves in `model`:`model` changed in place,
    or the model the code bound to that name.
    """
    for name in list(os.environ):
        if looks_secret(name):
            del os.environ[name]
    code = compile(change.code, CODE_FILE_NAME, "exec", dont_inherit=True)
    namespace: dict[str, object] = {
        **names,
        "__name__": "optichat_change",
        "model": model,
    }
    try:
        exec(code, namespace)
    except SystemExit as e:
        call = "exit()" if e.code is None else f"exit({e.code!r})"
        raise RuntimeError(
            f"the code called {call}; it must only change `model`, not end the process."
        ).with_traceback(e.__traceback__) from None
    if "model" not in namespace:
        raise TypeError(
            f"the code deleted `model`; it must leave the {description} to solve in it."
        )
    result = namespace["model"]
    if not isinstance(result, model_class):
        raise TypeError(
            f"after the code, `model` is of type {type(result).__name__}, not the "
            f"{description} to solve."
        )
    return result
