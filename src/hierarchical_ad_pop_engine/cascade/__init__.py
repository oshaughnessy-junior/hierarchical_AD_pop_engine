"""Merger cascades with explicit settings."""

from .settings import CascadeSettings, geta_g, geta_sup, kernel_K, kernel_upper_bound
from .soft_gate import run_soft_gate

__all__ = [
    "CascadeSettings",
    "geta_g",
    "geta_sup",
    "kernel_K",
    "kernel_upper_bound",
    "run_soft_gate",
]
