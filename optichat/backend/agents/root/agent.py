from google.adk.agents import Agent
from google.adk.tools.agent_tool import AgentTool

from optichat.backend.agents.modeler.agent import create_modeler_agent
from optichat.backend.agents.root.prompt import ROOT_PROMPT
from optichat.backend.agents.root.tools import ChatVersions, model_tools
from optichat.backend.config.llm import build_adk_model
from optichat.llm.models import ProfileConfig
from optichat.modeling.solvers import Solver


def create_root_agent(
    profile: ProfileConfig, versions: ChatVersions, solver: Solver
) -> Agent:
    """The root agent of `profile`: the assistant the user talks to.

    Its tools, `list_versions`, `list_components`, `get_component`,
    `get_parameter_effects`, `check_scenarios` and `get_infeasibility_diagnosis`,
    read `versions`: the versions of the chat's model, with the structure and
    infeasibility diagnosis of each one; `compare_versions` compares two of
    them (objective, data, values, binding constraints). Root never changes the
    model (S14): its tool `change_model` is the modeler
    (optichat/backend/agents/modeler), an AgentTool that takes the change in
    words and the version, changes it, solves it with `solver`, the solver of
    the run's message, and saves the result as a new version the other tools
    read. It has no callbacks, and writes nothing to the session state: it
    answers from what its messages tell it about the model and what its tools
    read.
    """
    return Agent(
        name="root_agent",
        model=build_adk_model(profile.root_agent),
        tools=[
            *model_tools(versions),
            AgentTool(agent=create_modeler_agent(profile, versions, solver)),
        ],
        description=(
            "OptiChat's assistant: explains an optimization model and its solution "
            "to practitioners."
        ),
        instruction=ROOT_PROMPT,
    )
