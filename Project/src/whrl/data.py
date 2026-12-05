"""Stage 1: data preparation.

Loads waves, storage locations and the four layouts, cleans them, and applies the
handling rules for the dataset limitations (see config.py and the report):
  * locations without coordinates are dropped (and counted);
  * layout cells are parsed as reference;size (not reference;quantity);
  * the four layouts are compared on the common set of reference-sizes they all hold;
  * waves are re-mapped onto each layout (historical locations are kept only for an
    'as-picked' reference row).
"""
from __future__ import annotations

import pickle
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


def _strip(df):
    df.columns = [c.strip() for c in df.columns]
    for c in df.select_dtypes("object"):
        df[c] = df[c].str.strip()
    return df


def load_support_points() -> dict[str, tuple[float, float]]:
    """The navigation CSV is malformed (no newlines). Each '(x, y, z)' is followed by its label."""
    txt = (C.DATA / "Support_Points_Navigation.csv").read_text(encoding="utf-8-sig")
    pts = re.findall(r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s*;?\s*([A-Z]{2}-\d{2})", txt)
    return {lab: (float(x), float(y)) for x, y, _, lab in pts}


def load_locations() -> pd.DataFrame:
    sl = pd.read_csv(C.DATA / "Storage_Location.csv")
    sl["originalLocation"] = sl.originalLocation.str.strip()
    return sl[["originalLocation", "x", "y", "z"]].rename(columns={"originalLocation": "loc"})


def parse_layout(name: str) -> pd.DataFrame:
    """Return long table: loc, slot, ref, size (one row per slot)."""
    fname, sep, first = C.LAYOUT_FILES[name]
    t = pd.read_csv(C.DATA / fname, sep=sep, encoding="utf-8-sig", dtype=str)
    t = t.rename(columns={t.columns[0]: "loc"})
    t["loc"] = t["loc"].str.strip()
    cells = t.set_index("loc").iloc[:, first - 1:]
    s = cells.stack().rename("cell").reset_index()
    s.columns = ["loc", "slot", "cell"]
    s["slot"] = s.groupby("loc").cumcount()
    parts = s.cell.str.split(";", expand=True)
    s["ref"] = parts[0].str.strip()
    s["size"] = parts[1].astype(float)
    return s[["loc", "slot", "ref", "size"]]


@dataclass
class Dataset:
    stops_xy: np.ndarray                      # (S, 2): x, aisle_y for each pick stop
    loc_stop: dict                            # location code -> stop index
    loc_z: dict                               # location code -> z
    items: list                               # item id -> (ref, size)
    item_index: dict                          # (ref, size) -> item id
    waves: pd.DataFrame                       # waveNumber, month, split
    wave_items: dict                          # wave -> list[(item, units)]
    wave_hist_locs: dict                      # wave -> list of historical location codes
    layouts: dict                             # name -> slot table (loc, slot, ref, size, stop)
    common_items: set                         # items present in all four provided layouts
    refs: list                                # references seen in training waves
    stats: dict = field(default_factory=dict)

    def layout_item_stops(self, slots: pd.DataFrame) -> dict[int, np.ndarray]:
        out = {}
        key = list(zip(slots.ref, slots["size"]))
        ids = [self.item_index.get(k, -1) for k in key]
        df = pd.DataFrame({"item": ids, "stop": slots.stop.values})
        df = df[df.item >= 0].drop_duplicates()
        for it, g in df.groupby("item"):
            out[int(it)] = np.sort(g.stop.values.astype(np.int32))
        return out

    def filtered_wave(self, w) -> list:
        return [(i, u) for i, u in self.wave_items[w] if i in self.common_items]


def build_dataset(force=False) -> Dataset:
    cache = C.CACHE / "dataset.pkl"
    if cache.exists() and not force:
        with open(cache, "rb") as f:
            return pickle.load(f)
    stats = {}
    sp = load_support_points()
    aisle_ys = np.array(sorted({y for (x, y) in sp.values()}))
    stats["support_points"] = len(sp)
    stats["picking_aisles_y"] = aisle_ys.tolist()

    sl = load_locations()
    # map each rack row to the adjacent picking aisle (nearest aisle y)
    sl["aisle_y"] = aisle_ys[np.abs(sl.y.values[:, None] - aisle_ys[None, :]).argmin(1)]
    stops = sl[["x", "aisle_y"]].drop_duplicates().sort_values(["aisle_y", "x"]).reset_index(drop=True)
    stop_id = {(r.x, r.aisle_y): i for i, r in stops.iterrows()}
    loc_stop = {r.loc: stop_id[(r.x, r.aisle_y)] for r in sl.itertuples()}
    loc_z = dict(zip(sl["loc"], sl.z))
    stats["storage_locations"] = len(sl)
    stats["pick_stops"] = len(stops)

    # ---------------- waves
    co = _strip(pd.read_csv(C.DATA / "Customer_Order.csv", sep=";", encoding="utf-8-sig"))
    pw = _strip(pd.read_csv(C.DATA / "Picking_Wave.csv", sep=";", encoding="utf-8-sig"))
    co["dt"] = pd.to_datetime(co.creationDate, dayfirst=True)
    wdate = co.groupby("waveNumber").dt.min()
    pw["size"] = pw["Size (US)"].astype(float)
    pw["units"] = pw["quantityToPick (units)"].astype(int)

    # ---------------- layouts
    layouts = {}
    for name in C.LAYOUT_FILES:
        s = parse_layout(name)
        n0 = s["loc"].nunique()
        s = s[s["loc"].isin(loc_stop)].copy()
        s["stop"] = s["loc"].map(loc_stop).astype(int)
        stats[f"layout_{name}_locations_dropped_no_coords"] = n0 - s["loc"].nunique()
        layouts[name] = s.reset_index(drop=True)

    keys = set(zip(pw.reference, pw["size"]))
    for s in layouts.values():
        keys |= set(zip(s.ref, s["size"]))
    items = sorted(keys)
    item_index = {k: i for i, k in enumerate(items)}

    pw["item"] = [item_index[k] for k in zip(pw.reference, pw["size"])]
    wave_items = {w: sorted(Counter(dict(g.groupby("item").units.sum())).items())
                  for w, g in pw.groupby("waveNumber")}
    wave_hist = {w: g.locations.tolist() for w, g in pw.groupby("waveNumber")}
    waves = pd.DataFrame({"waveNumber": sorted(wave_items)})
    waves["date"] = waves.waveNumber.map(wdate)
    waves["month"] = waves.date.dt.month
    waves["split"] = np.where(waves.month <= C.TRAIN_LAST_MONTH, "train", "test")

    # ---------------- coverage rule
    held = {n: set(item_index[k] for k in zip(s.ref, s["size"])) for n, s in layouts.items()}
    common = set.intersection(*held.values())
    demand = pw.groupby("item").units.sum()
    tot = demand.sum()
    for n, h in held.items():
        stats[f"coverage_units_{n}"] = float(demand[demand.index.isin(h)].sum() / tot)
    stats["coverage_units_common"] = float(demand[demand.index.isin(common)].sum() / tot)
    stats["common_items"] = len(common)

    refs = sorted(pw[pw.waveNumber.isin(waves.waveNumber[waves.split == "train"])].reference.unique())
    hist_locs = set(pw.locations)
    stats["historical_locations_without_coords"] = sorted(hist_locs - set(loc_stop))
    stats["waves"] = len(waves)
    stats["waves_train"] = int((waves.split == "train").sum())
    stats["waves_test"] = int((waves.split == "test").sum())

    ds = Dataset(stops.values.astype(float), loc_stop, loc_z, items, item_index, waves,
                 wave_items, wave_hist, layouts, common, refs, stats)
    with open(cache, "wb") as f:
        pickle.dump(ds, f)
    return ds
