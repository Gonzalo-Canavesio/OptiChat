from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from optichat.modeling.core.structure import ModelStructure

MAX_TITLE_LENGTH = 80
"""Most characters of a chat title."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ComponentMeaning(_Frozen):
    """What one component of the model means, which its structure cannot say."""

    name: str = Field(min_length=1)
    """Exact name of the component in the model's structure."""
    meaning: str = Field(min_length=1)
    """What it represents, in English, telling it apart from similar components."""
    phrases: tuple[str, ...]
    """How a practitioner would name it (e.g. "crude oil price"), so that agents can
    find it from what the user writes: in English, and also in the language of the
    user's locale and in that of the model's documentation when they are not
    English."""


class ModelDescription(_Frozen):
    """The illustrator's description of a model. It holds only meaning: the data
    (indexes, domains, instances, expressions, values) is in the model's structure."""

    title: str = Field(min_length=1, max_length=MAX_TITLE_LENGTH)
    """Chat title, in the user's language."""
    narrative: str = Field(min_length=1)
    """The model for the agents that retell it to the user, in English: its problem,
    who uses it, its decisions, data, rules and objective, without the solution, its
    status or results."""
    components: tuple[ComponentMeaning, ...]
    """The meaning of the model's components: every parameter, variable, constraint,
    named expression and the objective; sets and aliases when useful."""


def description_errors(
    description: ModelDescription, structure: ModelStructure
) -> list[str]:
    """What is wrong in the components of `description` for a model of `structure`;
    [] if nothing is.

    Every name must be a component of the structure, given once, and every
    parameter, variable, constraint, named expression and the objective must have
    an entry; sets, indexed sets and aliases may have one.
    """
    optional = [
        c.name for c in (*structure.sets, *structure.indexed_sets, *structure.aliases)
    ]
    required = [
        c.name
        for c in (
            *structure.parameters,
            *structure.variables,
            *structure.constraints,
            *structure.expressions,
            structure.objective,
        )
    ]
    known = {*optional, *required}
    names = [c.name for c in description.components]
    unknown = _unique(name for name in names if name not in known)
    repeated = _unique(name for name in names if names.count(name) > 1)
    missing = [name for name in required if name not in names]

    errors = []
    if unknown:
        errors.append(
            f"These names are not components of the model: {_names(unknown)}. Use "
            "the exact names in the model description you were given."
        )
    if repeated:
        errors.append(
            f"These components have more than one entry: {_names(repeated)}. Give "
            "each component one entry."
        )
    if missing:
        errors.append(
            f"These components have no entry: {_names(missing)}. Every parameter, "
            "variable, constraint, named expression and the objective needs one."
        )
    return errors


def _unique(names: Iterable[str]) -> list[str]:
    """`names` without repeats, in their first order."""
    return list(dict.fromkeys(names))


def _names(names: list[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)
