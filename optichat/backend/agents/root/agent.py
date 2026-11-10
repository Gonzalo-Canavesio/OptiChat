from google.adk.agents import Agent

from optichat.backend.agents.root.prompt import ROOT_PROMPT
from optichat.backend.config.llm import build_adk_model
from optichat.llm.models import ProfileConfig


def create_root_agent(profile: ProfileConfig) -> Agent:
    """The root agent of `profile`: the assistant the user talks to.

    It has no tools, sub-agents or callbacks yet, and writes nothing to the session
    state: it answers from what its messages tell it about the model.
    """
    return Agent(
        name="root_agent",
        model=build_adk_model(profile.root_agent),
        description=(
            "OptiChat's assistant: explains an optimization model and its solution "
            "to practitioners."
        ),
        instruction=ROOT_PROMPT,
    )
