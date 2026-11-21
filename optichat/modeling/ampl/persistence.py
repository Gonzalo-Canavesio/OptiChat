"""Saving and restoring an AMPL model (T4 of odd/tasks/ampl-language.md)."""

from pathlib import Path

from amplpy import AMPL


def save(model: AMPL, directory: Path) -> None:
    raise NotImplementedError("Saving AMPL models is not implemented yet.")


def restore(directory: Path) -> AMPL:
    raise NotImplementedError("Restoring AMPL models is not implemented yet.")
