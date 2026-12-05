# How the z coordinate is treated

Every storage location in `Storage_Location.csv` has coordinates (x, y, z), and z takes only the values 1, 2, 3, 4.
The dataset also ships four drawings, `Layout_Z1.0` … `Layout_Z4.0`, and its own notebook calls each z value a
"floor". In this project **z is treated as the rack level (shelf height), not as a separate walkable floor.**
This file explains why, what that means in the code, and how much the results depend on it.

## 1. What the data shows

| Evidence | Detail |
|---|---|
| **Navigation points are all at z = 1** | All 44 support points in `Support_Points_Navigation.csv` have z = 1.0. No aisles, stairs or lifts are given for z = 2, 3 or 4, so there is nowhere to walk on a "floor 2". |
| **Same (x, y) at every level** | Every z = 2 location has exactly the same (x, y) as a z = 1 location, and z = 3/4 locations sit above the middle of those bays. Example below. |
| **The level is a digit in the location code** | Codes are `aisle-bay-LS`, where L = level and S = slot. Levels 1–2 have slots 1–3; levels 3–4 have one wide slot (S = 0). This is a standard rack-location code. |
| **Upper levels exist only in some bays** | z = 1: 846 locations, z = 2: 846, z = 3: 301, z = 4: 299. 564 bay positions have levels 1–2 only; 281 have all four levels. |
| **Pickers almost never use levels 3–4** | See section 2. |

Example, bay A-14:

| Code | x | y | z |
|---|---|---|---|
| A-14-11, A-14-12, A-14-13 | 368, 352, 336 | 0 | 1 |
| A-14-21, A-14-22, A-14-23 | 368, 352, 336 | 0 | 2 |
| A-14-30 | 352 | 0 | 3 |
| A-14-40 | 352 | 0 | 4 |

The four drawings are horizontal slices through the racking (a plan view of each level). The dataset's
plotting code names them "floors", but nothing in the data describes a multi-storey building.

## 2. Historical picks by level

`Picking_Wave.csv` has 215,192 pick records. Matching their `locations` code to `Storage_Location.csv`:

| Level | Records | Share |
|---|---:|---:|
| z = 1 | 94,812 | 44.1 % |
| z = 2 | 96,770 | 45.0 % |
| z = 3 | 1 | < 0.001 % |
| z = 4 | 0 | 0 % |
| Unmapped: cross-aisle points RC-01, RC-03, RC-04, RC-05 (ground level) | 23,459 | 10.9 % |
| Unmapped: rack codes missing from the table (E/G/I/J/K-25-xx, K-26-20; level digit 1 or 2) | 50 | 0.02 % |
| Unmapped: other codes (C-0xx, ZN-COR, EX-*), level unknown | 100 | 0.05 % |
| **Total** | **215,192** | |

The 23,609 unmapped records are 22 distinct codes (listed in `results/data_stats.json` under
`historical_locations_without_coords`). 99.4 % of them are navigation-point labels on the right cross aisle, which
lie at ground level. Every unmapped rack code with a readable level digit says level 1 or 2. Even if all 100
records of unknown level were at z = 3–4, upper levels would be under 0.05 % of picks.

This is consistent with levels 3–4 being reserve (overstock) storage that refills the pick slots below. On its own
it is supporting evidence only; the main evidence is section 1 (navigation points at z = 1, identical x, y).

## 3. What this means in the code

- `src/whrl/data.py` groups locations by their (x, aisle) position. Every level of a bay, and both rack faces of the
  same aisle, share one **pick stop**. 2,292 locations become **466 pick stops**.
- Distances (`src/whrl/sim.py`) are walked on the ground-level aisle grid only. Picking from z = 4 costs the same
  walking as picking from z = 1 at that bay.
- A product stored at an upper level still counts as available at that stop, so z affects *which* stops hold an
  item, not *how far* the picker walks.
- The assumption is a named constant block in `src/whrl/config.py` ("Limitation: meaning of z").

## 4. Sensitivity check: z as floors

`scripts/s5_evaluate.py` (`floor_warehouse`) re-scores the layouts as if z were floors: a stop on floor z is a
separate node, changing floor means walking to the depot (lift) and paying 200 LU per floor, and the route ends on
floor 1. Result (REPORT.md Table E, nearest-neighbour router, 800 test waves):

| Assumption | Ranking of provided layouts (best first) |
|---|---|
| z = rack level (default) | Class < Hybrid < Random < Dedicated |
| z = floor, 200 LU per floor | Hybrid < Class < Random < Dedicated |

Only the order of the two best layouts changes. Every other conclusion holds.

## 5. What is not modelled

Vertical access time. Reaching level 3–4 probably needs a ladder or reach truck, but the model charges nothing
extra once the picker is at the bay. This hardly matters for routing (almost nobody picks up there), but the
slotting agent could move a fast-moving product into a top-level slot without penalty. Two possible fixes, not yet
implemented: a per-pick handling penalty for z ≥ 3, or excluding levels 3–4 from slotting as reserve storage.

## 6. Status of the assumption

A well-supported inference, not a confirmed fact: the dataset never defines z, and its authors use the word
"floor". The defensible claim is that the data is consistent with rack levels and inconsistent with walkable
floors, and that the conclusions barely change under the floor interpretation. Only the dataset authors
(de Assis et al., 2025) can confirm it.
