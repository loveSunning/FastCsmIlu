"""Framework-independent inference operators."""

from . import ops
from ._extension import compiled_arch, has_native
from .dispatch import available_backends

__all__ = ["ops", "available_backends", "compiled_arch", "has_native"]
