from google.adk.agents import Agent
from pydantic import BaseModel, Field

from optichat.backend.agents.modeler.prompt import MODELER_PROMPT
from optichat.backend.agents.modeler.tools import modeler_tools
from optichat.backend.agents.root.tools import ChatVersions
from optichat.backend.config.llm import build_adk_model
from optichat.llm.models import ProfileConfig
from optichat.modeling.solvers import Solver

MODELER_NAME = "change_model"
"""The modeler's name, which is also the name of the tool root calls it with."""


class ChangeRequest(BaseModel):
    """What root hands the modeler: the change in words and the version."""

    request: str = Field(
        description=(
            "The change to make, in the user's own words and terms (e.g. "
            '"+10% of the calorie requirement", "force x[wheat] to 5"), with '
            "every value the user gave."
        )
    )
    version: str = Field(
        default="",
        description=(
            "The model version to change, as list_versions gives it (e.g. "
            '"v1"). Empty only when the chat has one version.'
        ),
    )


def create_modeler_agent(
    profile: ProfileConfig, versions: ChatVersions, solver: Solver
) -> Agent:
    """The modeler of `profile`: the modeling specialist that makes every
    change to the model (S14), on the model of the profile's `generator_agent`.

    Root calls it as its tool `change_model` (an ADK AgentTool) with a
    ChangeRequest. Its tools, `list_components` and `get_component`, read
    `versions` as root's do; `make_change` changes one of them, solves it with
    `solver`, the solver of the run's message, and saves the result as a new
    version, at most 3 failed attempts per request and none after a version
    that could not be created. Its answer, the text
    make_change returned or why no version was created, is what root gets.
    """
    return Agent(
        name=MODELER_NAME,
        model=build_adk_model(profile.generator_agent),
        tools=[*modeler_tools(versions, solver)],
        input_schema=ChangeRequest,
        description=(
            "Changes a version of the model and solves it again, saving the "
            "result as a new version (v1, v2, ...) created from it; the parent "
            "never changes. Use it for every change of the model: what-if "
            "(a new value, an amount or a percentage of a parameter entry, a new "
            "bound of a variable), why-not (force a decision: fix a variable at "
            "the value the user asks about), unfixing a variable fixed earlier, "
            "and a fix the user chose for an infeasible version. Give the "
            "change in the user's words, with every value they gave: it reads "
            "the current values and computes the new ones itself. It answers "
            "with the new version's name, its parent, the changes as applied, "
            "warnings to pass on to the user, how solving ended and the "
            "objective with its change from the parent; or, when it created no "
            "version, why (an error, or what is missing from the request: ask "
            "the user for it). Solving may take a while."
        ),
        instruction=MODELER_PROMPT,
    )
