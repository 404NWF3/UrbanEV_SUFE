"""UrbanEV hourly panel, version checks and chronological prediction origins."""
import hashlib
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "数据"
RESULTS = ROOT / "结果"
OUT = Path(os.environ.get("URBANEV_BASELINE_OUT", RESULTS / "基准"))
WORK = Path(os.environ.get("URBANEV_WORK", str(Path(tempfile.gettempdir()) / "urbanev-hourly-1248-v1")))
for directory in (WORK, OUT):
    directory.mkdir(parents=True, exist_ok=True)
COMMIT = "44f2aa0c8d89f192bce00bafb0def74a21b39c68"
DIGEST = {
    "occupancy.csv": "1b9099b8c6c33510a2c48a79c4b524b01f6a2f5df45b9d604361b22ad4bc5211",
    "inf.csv": "03c9830965e9e99b29adfb8cceed0eba98d37631f514273cb3fe61f80d63de7c",
}
WINDOW = 168
TAU = 0.8
SEEDS = (17, 29, 43)
FIT_SIZE = 65536


class Panel:
    def __init__(self):
        for name, digest in DIGEST.items():
            path = DATA / name
            if not path.exists():
                from urllib.request import urlopen
                url = f"https://raw.githubusercontent.com/IntelligentSystemsLab/UrbanEV/{COMMIT}/data/{name}"
                with urlopen(url, timeout=120) as response:
                    content = response.read()
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Unexpected remote file: {name}")
                DATA.mkdir(exist_ok=True)
                path.write_bytes(content)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Data version mismatch: {name}")
        occ = pd.read_csv(DATA / "occupancy.csv", index_col=0, parse_dates=True)
        info = pd.read_csv(DATA / "inf.csv")
        self.time = pd.DatetimeIndex(occ.index)
        assert self.time.equals(pd.date_range("2022-09-01", "2023-02-28 23:00", freq="h"))
        assert info.station_id.is_unique and not occ.columns.duplicated().any()
        self.zones = np.sort(occ.columns.astype(int))
        grouped = info.groupby("TAZID").agg(capacity=("charge_count", "sum"), stations=("station_id", "count"))
        assert set(grouped.index) == set(self.zones)
        self.capacity = grouped.loc[self.zones, "capacity"].to_numpy()
        self.stations = grouped.loc[self.zones, "stations"].to_numpy()
        self.occ = occ[self.zones.astype(str)].to_numpy(dtype=np.float64)
        self.r = self.occ / self.capacity
        assert self.r.shape == (4344, 275) and np.isfinite(self.r).all()
        assert np.all((self.r >= 0) & (self.r <= 1)) and self.capacity.min() > 0
        self.state = self.r >= TAU  # derive the labels before reducing storage precision
        self.nz = len(self.zones)
        self.window_view = np.lib.stride_tricks.sliding_window_view(
            np.ascontiguousarray(self.r.T, dtype=np.float32), WINDOW, axis=1)
        self.bounds = {"train": (WINDOW, self.time.get_loc("2022-12-01 00:00")),
                       "val": (self.time.get_loc("2022-12-01 00:00"), self.time.get_loc("2023-01-01 00:00")),
                       "test": (self.time.get_loc("2023-01-01 00:00"), len(self.time))}

    def ids(self, split):
        a, b = self.bounds[split]
        return np.arange(a * self.nz, b * self.nz)

    def sample(self, split, n, seed):
        ids = self.ids(split)
        return np.sort(np.random.default_rng(seed).choice(ids, n, replace=False))

    def fit_ids(self):
        return self.sample("train", FIT_SIZE, 1248)

    def windows(self, ids):
        j, z = np.divmod(ids, self.nz)
        return self.window_view[z, j - WINDOW]

    def targets(self, ids):
        j, z = np.divmod(ids, self.nz)
        return self.r[j, z], self.state[j, z], self.state[j-1, z]


def save_predictions(key, split, score, continuous=None):
    items = {"score": np.asarray(score, dtype=np.float32)}
    if continuous is not None:
        items["continuous"] = np.asarray(continuous, dtype=np.float32)
    np.savez(WORK / f"{key}-{split}.npz", **items)

