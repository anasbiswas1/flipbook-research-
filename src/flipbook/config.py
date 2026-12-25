"""Project constants, seeds and paths.

Every notebook imports this module first. Paths resolve to the Drive root when the
repository lives on Google Drive and to the repository folder otherwise, so the same
code runs on Colab and on a plain machine.
"""
from __future__ import annotations

import os
from pathlib import Path

RUNTIME_VERSION = 1

# ---------------------------------------------------------------- calendar shape
SLOTS = 16                 # four days of four slots
DAYS = 4
USERS_PER_GROUP = 5
MEETINGS_PER_WEEK = 3
PARTICIPANTS = 3
RECURRING_PER_USER = 6     # 2 high, 2 medium, 2 low
BLOCKED_PER_WEEK = 5
TIERS = (1, 2, 3)          # low, medium, high (displayed to an LLM as 1, 10, 100)
TIER_DISPLAY = {0: "free", 1: "low", 2: "medium", 3: "high"}
DELTA = 3                  # largest card value, the exponential mechanism's sensitivity
FAIL_PENALTY = 4           # tier units charged when a meeting cannot be scheduled

# ---------------------------------------------------------------- suite sizes
WEEKS_SCRIPTED = 21        # prefixes 1, 5, 10, 20; held-out week 21
WEEKS_LLM = 11             # prefixes 1, 5, 10; held-out week 11
PREFIXES_SCRIPTED = (1, 5, 10, 20)
PREFIXES_LLM = (1, 5, 10)
N_TRAIN, N_DEV, N_TEST, N_CONTROL = 80, 20, 20, 20
EPOCHS_SCRIPTED = (5, 20)
EPOCH_LLM = 10

# ---------------------------------------------------------------- mechanism grids
P_GRID = (0.5, 0.6, 0.75)
EPS_C_GRID = (0.5, 1.0, 2.0)
A_GRID = (0.6, 0.74, 0.9)
SOFTMAX_TARGET = 0.75      # cheap slot wins a decisive two-slot contest this often under B0s

# ---------------------------------------------------------------- seeds
SEED_SUITE = 20261223
SEED_SIM = 7

# ---------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[2]
_drive_root = os.environ.get("FLIPBOOK_DRIVE_ROOT")
DRIVE_ROOT = Path(_drive_root) if _drive_root else REPO_ROOT.parent
DATA_DIR = Path(os.environ.get("FLIPBOOK_DATA_DIR", DRIVE_ROOT / "data"))
CACHE_DIR = Path(os.environ.get("FLIPBOOK_CACHE_DIR", DRIVE_ROOT / "cache"))
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPO_ROOT / "figures"
DOCS_DIR = REPO_ROOT / "docs"

for _d in (DATA_DIR, CACHE_DIR, REPORTS_DIR, FIGURES_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
