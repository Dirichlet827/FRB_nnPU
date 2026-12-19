"""Reproduce the CHIME/FRB nnPU analysis from self-contained tables and weights."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("width_ms", "log_energy", "log_luminosity", "log_tb", "q")
