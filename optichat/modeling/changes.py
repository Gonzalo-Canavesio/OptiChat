"""Changes to a model version, the same for every modeling language, and their
validation against the version's structure (odd/tasks/what-if-versions.md, T2:
S3). A version is changed only with code (odd/tasks/modeler-repl-variants.md,
S11); applying it to a real model is each language's job."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from optichat.modeling.structure import ModelStructure


class _Change(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CodeChange(_Change):
    """A change to a model (new data, bounds, a new set, parameter, variable or
    constraint, a nonlinear formula, a rewritten rule), as Python written for
    the model's language. It runs only in the child process that creates the
    version, with `model` bound to the restored model (and the language's
    module, e.g. `pyo` for Pyomo, `gp` for GAMSPy); the model the code leaves in
    `model` is solved. It must be the only change of its list, and
    deterministic: GAMSPy runs it again whenever it restores the version. The
    chat shows only its `description`, never its `code`."""

    kind: Literal["code"] = "code"
    description: str
    """One line, what the code changes, in the user's words."""
    code: str
    """The Python code, at most MAX_CODE_CHARACTERS characters."""


ModelChange = CodeChange
"""One change to a model: a version.json or gamspy.json change of another
`kind` than "code" (a typed change saved before T10 of
odd/tasks/modeler-repl-variants.md) fails to parse."""


MAX_CODE_CHARACTERS = 20_000
"""The longest code a CodeChange may have."""


class InvalidChangeError(ValueError):  # the name the design chose
    """Why a list of changes cannot apply to a model. Its message is for the user:
    it names the change (its position, from 1, and its entry) and why."""

    def __init__(self, position: int | None, entry: str | None, reason: str) -> None:
        self.position = position
        self.entry = entry
        self.reason = reason
        where = "" if position is None else f"Change {position} ({entry}): "
        super().__init__(where + reason)


def validate_changes(
    structure: ModelStructure, changes: Sequence[ModelChange]
) -> tuple[ModelChange, ...]:
    """Check that `changes` can apply to the model whose structure is
    `structure`, and return them. Raise InvalidChangeError for the first change
    that cannot.

    A code change is the only change of its list, with a description and code
    that are not blank, code of at most MAX_CODE_CHARACTERS characters that
    compiles as Python (see `_code_change`: nothing of it runs here).
    """
    if not changes:
        raise InvalidChangeError(None, None, "Give at least one change.")
    if len(changes) > 1:
        raise _Invalid(1, "code")(
            "a code change must be the only change of its call: make the other "
            "changes in another call, or write them in the code."
        )
    return (_code_change(changes[0], _Invalid(1, "code")),)


def _code_change(change: CodeChange, invalid: "_Invalid") -> CodeChange:
    """`change`, checked without running any of its code: compile() only
    parses and compiles it (no import, no statement runs)."""
    if not change.description.strip():
        raise invalid(
            "its description is empty: say in one line what the code changes."
        )
    if not change.code.strip():
        raise invalid("its code is empty.")
    if len(change.code) > MAX_CODE_CHARACTERS:
        raise invalid(
            f"its code has {len(change.code)} characters, more than the "
            f"{MAX_CODE_CHARACTERS} allowed."
        )
    try:
        compile(change.code, CODE_FILE_NAME, "exec", dont_inherit=True)
    except SyntaxError as e:
        raise invalid(f"its code is not valid Python: {e.msg} (line {e.lineno}).")
    except (ValueError, RecursionError, MemoryError) as e:
        # e.g. a null byte, or nesting too deep for the compiler
        raise invalid(f"its code is not valid Python: {type(e).__name__}: {e}.")
    return change


CODE_FILE_NAME = "<change>"
"""The file name a CodeChange's code is compiled under, so a traceback tells its
lines apart."""


@dataclass(frozen=True)
class _Invalid:
    """Makes the InvalidChangeError of one change of the list."""

    position: int
    entry: str

    def __call__(self, reason: str) -> InvalidChangeError:
        return InvalidChangeError(self.position, self.entry, reason)


CREDENTIAL_VARIABLES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "OLLAMA_API_KEY",
)
"""The environment variables with the API keys of the LLM providers OptiChat
knows (optichat/llm/providers/registry.py PROVIDERS), which LiteLLM reads.
run_code removes them, and every other variable whose name ends in _API_KEY,
before a CodeChange's code runs: a second line of defense, since run_in_child
already starts the child from a clean explicit environment
(optichat/modeling/child.py child_environment)."""


BARE_NAME_MODULES = ("pyomo.environ",)
"""The modules among run_code's `modules` whose names the code also gets bare,
as `from pyomo.environ import *` gives them (Constraint, Var, ...): Pyomo models
often import it so (examples/bid/bid.py), and code copied from one in that style
must run (odd/tasks/structural-change-fixes.md, S18). GAMSPy's and AMPL's code
gets only its module's alias."""


def run_code[M](
    model: M, change: CodeChange, model_class: type[M], description: str, **modules
) -> M:
    """Run `change`'s code with `model` and `modules` (each language's own, e.g.
    pyo=pyomo.environ) as its globals, after the names `from <module> import *`
    gives for each module in BARE_NAME_MODULES, and return what it leaves in
    `model`: `model` changed in place, or the model the code bound to that name.

    The code is written by an LLM and runs with this process's permissions, so
    only the child process that creates a version (what_if) or restores one may
    call it, and before it runs, the credential environment variables
    (CREDENTIAL_VARIABLES) are removed from this process. Raise TypeError if the
    code leaves in `model` something that is not a `model_class` (`description`
    names it, e.g. "Pyomo ConcreteModel"), RuntimeError if it exits, and
    whatever the code itself raises.
    """
    for name in list(os.environ):
        if name in CREDENTIAL_VARIABLES or name.upper().endswith("_API_KEY"):
            del os.environ[name]
    code = compile(change.code, CODE_FILE_NAME, "exec", dont_inherit=True)
    namespace: dict[str, object] = {"__name__": "optichat_change"}
    for module in modules.values():
        name = getattr(module, "__name__", None)
        if name in BARE_NAME_MODULES:
            exec(f"from {name} import *", namespace)
    namespace.update(modules, model=model)
    try:
        exec(code, namespace)
    except SystemExit as e:
        raise RuntimeError(
            f"the code called exit({e.code!r}); it must only change `model`."
        ).with_traceback(e.__traceback__) from None
    result = namespace.get("model")
    if not isinstance(result, model_class):
        raise TypeError(
            f"after the code, `model` is a {type(result).__name__}, not the "
            f"{description} to solve."
        )
    return result
