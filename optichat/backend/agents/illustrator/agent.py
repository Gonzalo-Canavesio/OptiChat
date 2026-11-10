from pathlib import Path

from google.adk.agents import Agent

from optichat.backend.agents.illustrator.prompt import ILLUSTRATOR_PROMPT
from optichat.backend.agents.illustrator.tools import (
    Submissions,
    read_uploaded_file_tool,
    submit_description_tool,
)
from optichat.backend.config.llm import build_adk_model
from optichat.backend.initialization import InitializedModel
from optichat.llm.models import ProfileConfig


def create_illustrator_agent(
    profile: ProfileConfig,
    model: InitializedModel,
    model_dir: Path,
    submissions: Submissions,
    paper: Path | None = None,
) -> Agent:
    """The illustrator of `profile`, for one description of `model`.

    Its tools are built for that model: it submits the description with
    `submit_description`, which records the accepted one in `submissions`, and reads
    the files uploaded with the model, saved in `model_dir`, and the text paper
    `paper` (never a PDF), when given, with `read_uploaded_file`.
    """
    return Agent(
        name="illustrator_agent",
        model=build_adk_model(profile.illustrator_agent),
        tools=[
            submit_description_tool(model.structure, submissions),
            read_uploaded_file_tool(model, model_dir, paper),
        ],
        description=(
            "Describes what an optimization model means: its problem, decisions, "
            "data, rules and objective, and what each of its components "
            "represents, for domain practitioners."
        ),
        instruction=ILLUSTRATOR_PROMPT,
    )
