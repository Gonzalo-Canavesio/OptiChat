from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, get_original_bases
from typing import Any, ClassVar, get_args, get_origin

from optichat.modeling.changes import ModelChange
from optichat.modeling.diagnosis import ElasticModel, IisMember
from optichat.modeling.solvers import Solver
from optichat.modeling.structure import ModelStructure
from optichat.modeling.termination import TerminationCondition


class ModelingLanguage[M](ABC):
    """A modeling language OptiChat can load, solve and save models of, which are
    instances of M.

    To add one, subclass ModelingLanguage[<model class>], set `name`, implement
    every abstract method and list an instance in registry.LANGUAGES. It must be
    able to use every Solver.
    """

    name: ClassVar[str]
    """Identifies the language, e.g. "Pyomo"."""
    model_class: type[M]
    """M, the class of its models, which a model file must define an instance of.

    Taken from the subclass's base, so that the class is written only there.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in get_original_bases(cls):
            if get_origin(base) is ModelingLanguage:
                (cls.model_class,) = get_args(base)
                return
        if not hasattr(cls, "model_class"):
            raise TypeError(
                f"{cls.__name__} must subclass ModelingLanguage[<model class>]."
            )

    @property
    def model_description(self) -> str:
        """How messages name its models: the language and model class (e.g.
        "Pyomo ConcreteModel"), or "<language> object" when the class has the
        language's name (amplpy's AMPL)."""
        class_name = self.model_class.__name__
        return f"{self.name} {'object' if class_name == self.name else class_name}"

    def find_model(self, module: ModuleType) -> M | None:
        """The model that `module` defines, None if it defines none.

        Raise ValueError, with a user-facing message, if it defines several.
        """
        values = vars(module).values()
        models = list(
            {id(v): v for v in values if isinstance(v, self.model_class)}.values()
        )
        if len(models) > 1:
            raise ValueError(
                f"The file defines {len(models)} {self.model_description}s; "
                "it must define one."
            )
        return models[0] if models else None

    @abstractmethod
    def solve(
        self, model: M, solver: Solver, time_limit: float | None = None
    ) -> TerminationCondition:
        """Solve the model with `solver` and return how it ended.

        Raise RuntimeError, with a user-facing message, if the solver can't be used
        or fails.
        """

    @abstractmethod
    def structure(
        self, model: M, termination_condition: TerminationCondition
    ) -> ModelStructure:
        """The model's content, independent of the language, for the agents that
        describe it.

        The model must already be solved, with `termination_condition` as how
        solving it ended.
        """

    @abstractmethod
    def apply_changes(self, model: M, changes: Sequence[ModelChange]) -> M:
        """Apply `changes` to `model`, in order, and return the model to use from
        then on: `model` itself, changed in place, unless a change needs a new
        model object (GAMSPy rebuilds its gp.Model to leave out an equation), in
        which case `model` must no longer be used.

        They must be the changes validate_changes returned for the model's
        structure, so they can apply and name every entry with the model's own
        labels. Raise ValueError if the model still has no such entry.
        """

    @abstractmethod
    def save(self, model: M, directory: Path) -> None:
        """Write the model's files into `directory`, which exists and holds only
        this model (one saved version), overwriting the files of an earlier save.

        They must hold everything `restore` needs, in another process too.
        """

    @abstractmethod
    def restore(self, directory: Path) -> M:
        """The model `save` wrote into `directory`, ready to be modified and solved
        again, and complete: its structure and diagnosis can be extracted. It may
        run the model's own code (GAMSPy runs its model file again), so only a
        child process may call it; it never writes into `directory`."""

    @abstractmethod
    def elastic_model(self, model: M, solver: Solver) -> ElasticModel:
        """An elastic model of `model`, solved with `solver`, for the infeasibility
        diagnosis (see diagnosis.ElasticModel).

        It is built on a copy: `model` is never modified.
        """

    @abstractmethod
    def gurobi_iis(self, model: M, time_limit: float) -> tuple[IisMember, ...] | None:
        """An irreducible infeasible subsystem of the infeasible `model`, computed
        with Gurobi within `time_limit` seconds; None if Gurobi finds none in time.

        Only called when the chat's solver is Gurobi. `model` is never modified.
        Any error is taken as no IIS.
        """
