from types import ModuleType
from typing import Any

from optichat.modeling.languages.ampl.language import AMPL
from optichat.modeling.languages.base import ModelingLanguage
from optichat.modeling.languages.gamspy.language import GAMSPy
from optichat.modeling.languages.pyomo.language import Pyomo

# To support a new modeling language, add a package with its ModelingLanguage
# subclass and list an instance here.
LANGUAGES: list[ModelingLanguage[Any]] = [Pyomo(), GAMSPy(), AMPL()]


def language_names() -> str:
    """The names of the supported languages, for the user: "Pyomo, GAMSPy or
    AMPL"."""
    names = [language.name for language in LANGUAGES]
    return " or ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _with_article(noun: str) -> str:
    return f"{'an' if noun[:1].upper() in 'AEIOU' else 'a'} {noun}"


def get_language(name: str) -> ModelingLanguage[Any]:
    """Return the language registered under `name`; raise ValueError if none."""
    for language in LANGUAGES:
        if language.name == name:
            return language
    raise ValueError(f"Unknown modeling language '{name}'.")


def language_of(model: Any) -> ModelingLanguage[Any]:
    """Return the language `model` is written in; raise ValueError if none."""
    for language in LANGUAGES:
        if isinstance(model, language.model_class):
            return language
    raise ValueError(f"OptiChat cannot handle models of type {type(model).__name__}.")


def find_model(module: ModuleType) -> tuple[ModelingLanguage[Any], Any]:
    """The model a model file defines and its language.

    Raises ValueError, with a user-facing message, unless the module defines
    exactly one model to analyze.
    """
    found = []
    for language in LANGUAGES:
        model = language.find_model(module)
        if model is not None:
            found.append((language, model))
    if not found:
        model_types = " or ".join(
            _with_article(language.model_description) for language in LANGUAGES
        )
        raise ValueError(f"The file must define {model_types}; found none.")
    if len(found) > 1:
        names = " and ".join(language.name for language, _ in found)
        raise ValueError(f"The file defines {names} models; it must define one model.")
    return found[0]
