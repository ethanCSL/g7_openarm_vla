"""A fast learned model of the contact, distilled from the identified simulation: see README.md."""

from .model import ContactModel
from .window import COORDINATES, MODES, SLIPS, Ahead, Reading, Window

__all__ = ["COORDINATES", "MODES", "SLIPS", "Ahead", "ContactModel", "Reading", "Window"]
