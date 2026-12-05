"""Paths and global assumptions for the project.

Every assumption that addresses a dataset limitation is defined here so it can be
changed in one place and is cited in the report.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company" / \
    "Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
FIGS = RESULTS / "figures"
for p in (RESULTS, CACHE, FIGS):
    p.mkdir(parents=True, exist_ok=True)

# ---- Limitation: units -------------------------------------------------------
# Coordinates are reported by the README as metres, but bays are 16 units apart and the
# y-axis spans 1,440 units. We report distances in layout units (LU) and treat
# 1 LU = 0.1 m (decimetre) only as an indicative conversion.
LU_TO_M = 0.1

# ---- Limitation: navigation graph has no edges ---------------------------------
# The dataset's own plotting code connects support points that share x (vertical
# cross aisles) or share y (horizontal picking aisles). We use exactly that grid.
CROSS_AISLES_X = (66.0, 403.0, 686.0)          # LC, CC, RC columns

# ---- Limitation: depot not given ----------------------------------------------
# Assumed at the bottom of the central cross aisle (support point CC-01).
# Sensitivity: LC-01 and RC-01.
DEPOTS = {"CC-01": (403.0, -29.0), "LC-01": (66.0, -29.0), "RC-01": (686.0, -29.0)}
DEFAULT_DEPOT = "CC-01"

# ---- Limitation: meaning of z --------------------------------------------------
# z=1 and z=2 share identical (x, y) and location codes differ only in the level digit,
# so z is treated as rack level (no extra horizontal travel). Sensitivity in eval.
FLOOR_PENALTY_LU = 200.0   # used only in the "z = floor" sensitivity check

# ---- Temporal split -------------------------------------------------------------
TRAIN_LAST_MONTH = 7       # Jan..Jul train, Aug..Oct test

LAYOUT_FILES = {
    "Random": ("Random_Storage.csv", ",", 1),
    "Class": ("Class_Based_Storage.csv", ";", 2),
    "Dedicated": ("Dedicated_Storage.csv", ";", 2),
    "Hybrid": ("Hybrid_Storage.csv", ";", 2),
}
SEED = 0
