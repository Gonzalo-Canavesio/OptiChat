"""Applying ModelChanges to an AMPL model (T4 of odd/tasks/ampl-language.md)."""

from collections.abc import Sequence

from amplpy import AMPL

from optichat.modeling.changes import ModelChange


def apply_changes(model: AMPL, changes: Sequence[ModelChange]) -> None:
    raise NotImplementedError("AMPL changes are not implemented yet.")
