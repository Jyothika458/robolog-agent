"""NASA C-MAPSS turbofan run-to-failure dataset: download, load, label with RUL.

Reference: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation", PHM 2008.
"""
from __future__ import annotations

import io
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CMAPSS_URLS = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
]

# sensor index -> (symbol, description, unit)
CMAPSS_SENSORS = {
    1: ("T2", "Total temperature at fan inlet", "degR"),
    2: ("T24", "Total temperature at LPC outlet", "degR"),
    3: ("T30", "Total temperature at HPC outlet", "degR"),
    4: ("T50", "Total temperature at LPT outlet", "degR"),
    5: ("P2", "Pressure at fan inlet", "psia"),
    6: ("P15", "Total pressure in bypass-duct", "psia"),
    7: ("P30", "Total pressure at HPC outlet", "psia"),
    8: ("Nf", "Physical fan speed", "rpm"),
    9: ("Nc", "Physical core speed", "rpm"),
    10: ("epr", "Engine pressure ratio (P50/P2)", "-"),
    11: ("Ps30", "Static pressure at HPC outlet", "psia"),
    12: ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    13: ("NRf", "Corrected fan speed", "rpm"),
    14: ("NRc", "Corrected core speed", "rpm"),
    15: ("BPR", "Bypass ratio", "-"),
    16: ("farB", "Burner fuel-air ratio", "-"),
    17: ("htBleed", "Bleed enthalpy", "-"),
    18: ("Nf_dmd", "Demanded fan speed", "rpm"),
    19: ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    20: ("W31", "HPT coolant bleed", "lbm/s"),
    21: ("W32", "LPT coolant bleed", "lbm/s"),
}

CMAPSS_COLUMNS = ["unit", "cycle", "op_1", "op_2", "op_3"] + [f"s_{i}" for i in range(1, 22)]


def _find(data_dir: Path, name: str) -> Path | None:
    hits = list(data_dir.rglob(name))
    return hits[0] if hits else None


def _extract_nested(zbytes: bytes, out_dir: Path, depth: int = 0) -> None:
    """Extract a zip, recursing into zips found inside it (the NASA archive nests them)."""
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            data = zf.read(member)
            if member.lower().endswith(".zip") and depth < 3:
                _extract_nested(data, out_dir, depth + 1)
            else:
                target = out_dir / Path(member).name
                target.write_bytes(data)


def download_cmapss(data_dir: str | Path = "data/cmapss", quiet: bool = False) -> Path:
    """Download C-MAPSS into ``data_dir`` (skips if already present). Returns the folder."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if _find(data_dir, "train_FD001.txt"):
        return data_dir
    last_err = None
    for url in CMAPSS_URLS:
        try:
            if not quiet:
                print(f"[cmapss] downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 robolog-agent"})
            with urllib.request.urlopen(req, timeout=120) as r:
                payload = r.read()
            _extract_nested(payload, data_dir)
            if _find(data_dir, "train_FD001.txt"):
                if not quiet:
                    print(f"[cmapss] extracted to {data_dir}")
                return data_dir
        except Exception as e:  # network errors, bad zips
            last_err = e
            if not quiet:
                print(f"[cmapss]   failed: {e}")
    raise RuntimeError(
        "Could not download C-MAPSS automatically. Download CMAPSSData.zip manually from "
        "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data and unzip it into "
        f"{data_dir}. Last error: {last_err}"
    )


def _read_txt(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(CMAPSS_COLUMNS)]
    df.columns = CMAPSS_COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def synthetic_cmapss(n_units: int = 100, seed: int = 0) -> pd.DataFrame:
    """C-MAPSS-*like* data, used only when the real dataset cannot be downloaded (offline tests).

    Results produced on this data must NOT be reported as C-MAPSS results.
    """
    rng = np.random.default_rng(seed)
    base = {1: 518.67, 2: 642.68, 3: 1590.52, 4: 1408.93, 5: 14.62, 6: 21.61, 7: 553.37,
            8: 2388.10, 9: 9065.24, 10: 1.30, 11: 47.54, 12: 521.41, 13: 2388.10, 14: 8143.75,
            15: 8.44, 16: 0.03, 17: 393.21, 18: 2388.0, 19: 100.0, 20: 38.82, 21: 23.29}
    # degradation direction * magnitude at end-of-life
    drift = {2: 1.2, 3: 25.0, 4: 30.0, 7: -4.0, 8: 0.25, 9: 40.0, 11: 1.2, 12: -3.5, 13: 0.25,
             14: 35.0, 15: 0.25, 17: 6.0, 20: -1.0, 21: -0.6}
    noise = {2: 0.5, 3: 6.0, 4: 9.0, 6: 0.0015, 7: 0.9, 8: 0.07, 9: 22.0, 11: 0.27, 12: 0.74,
             13: 0.07, 14: 19.0, 15: 0.037, 17: 1.5, 20: 0.18, 21: 0.11}
    rows = []
    for u in range(1, n_units + 1):
        life = int(rng.integers(128, 363))
        cyc = np.arange(1, life + 1)
        h = np.exp(4.0 * (cyc / life - 1.0))  # health index: ~0 early, 1 at failure
        block = {"unit": np.full(life, u), "cycle": cyc,
                 "op_1": rng.normal(0, 0.0022, life).round(4),
                 "op_2": rng.normal(0, 0.0003, life).round(4),
                 "op_3": np.full(life, 100.0)}
        for i in range(1, 22):
            v = base[i] + drift.get(i, 0.0) * h + rng.normal(0, noise.get(i, 0.0), life)
            block[f"s_{i}"] = v
        rows.append(pd.DataFrame(block))
    df = pd.concat(rows, ignore_index=True)
    df["s_17"] = df["s_17"].round(0)
    for c in [f"s_{i}" for i in range(1, 22)]:
        df[c] = df[c].round(4)
    return df


def load_cmapss(subset: str = "FD001", data_dir: str | Path = "data/cmapss",
                allow_synthetic: bool = False, quiet: bool = False):
    """Load one C-MAPSS subset.

    Returns ``(train, test, rul_test)``. ``train`` has an added ``RUL`` column
    (remaining useful life = last cycle of the unit - current cycle).
    ``train.attrs['synthetic']`` is True only when the synthetic fallback was used.
    """
    data_dir = Path(data_dir)
    try:
        download_cmapss(data_dir, quiet=quiet)
        train = _read_txt(_find(data_dir, f"train_{subset}.txt"))
        test = _read_txt(_find(data_dir, f"test_{subset}.txt"))
        rul = pd.read_csv(_find(data_dir, f"RUL_{subset}.txt"), header=None, names=["RUL"])
        rul.insert(0, "unit", np.arange(1, len(rul) + 1))
        synthetic = False
    except Exception as e:
        if not allow_synthetic:
            raise
        warnings.warn(f"C-MAPSS unavailable ({e}); using SYNTHETIC C-MAPSS-like data. "
                      "Do not report these numbers as C-MAPSS results.")
        train = synthetic_cmapss(seed=0)
        full = synthetic_cmapss(n_units=100, seed=1)
        life = full.groupby("unit")["cycle"].max()
        cut = (life * 0.7).astype(int).clip(lower=31)
        test = full[full["cycle"] <= full["unit"].map(cut)].reset_index(drop=True)
        rul = (life - cut).rename("RUL").reset_index()
        synthetic = True
    train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    train.attrs["synthetic"] = synthetic
    return train, test, rul
