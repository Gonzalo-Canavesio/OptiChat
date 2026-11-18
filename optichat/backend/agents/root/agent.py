from google.adk.agents import Agent

from optichat.backend.agents.root.prompt import ROOT_PROMPT
from optichat.backend.agents.root.tools import ChatStructure, model_tools
from optichat.backend.config.llm import build_adk_model
from optichat.llm.models import ProfileConfig
from optichat.modeling.solvers import Solver


def create_root_agent(
    profile: ProfileConfig, structure: ChatStructure, solver: Solver
) -> Agent:
    """The root agent of `profile`: the assistant the user talks to.

    Its tools, `list_components`, `get_component`, `get_parameter_effects`,
    `check_scenarios` and `get_infeasibility_diagnosis`, read `structure`, the
    structure of the chat's model and its infeasibility diagnosis; `solver` is
    the solver of the run's message, for the tools that solve the model. It
    has no sub-agents or callbacks, and writes nothing to the session state: it
    answers from what its messages tell it about the model and what its tools
    read.
    """
    return Agent(
        name="root_agent",
        model=build_adk_model(profile.root_agent),
        tools=[*model_tools(structure, solver)],
        description=(
            "OptiChat's assistant: explains an optimization model and its solution "
            "to practitioners."
        ),
        instruction=ROOT_PROMPT,
    )
