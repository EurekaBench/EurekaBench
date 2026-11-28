"""Integrity-checked weather inputs; no observed streamflow or target parameters."""
import hashlib
import json
from pathlib import Path

import numpy as np

WEATHER_KEYS = frozenset(("basin_id", "huc", "dates", "prcp", "pet", "tmean"))


def load_weather(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "dataset.json").read_text())
    path = directory / "weather.npz"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != manifest["weather_sha256"]:
        raise RuntimeError("hydrology weather archive checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != WEATHER_KEYS:
            raise RuntimeError("weather archive must contain only the six declared forcing arrays")
        arrays = {key: archive[key] for key in WEATHER_KEYS}
    ids = arrays["basin_id"]
    dates = arrays["dates"]
    if ids.ndim != 1 or ids.dtype.kind not in "US" or len(set(ids.tolist())) != len(ids):
        raise RuntimeError("invalid or duplicate weather catchment ids")
    if arrays["huc"].shape != ids.shape or dates.ndim != 2 or dates.shape[1] != 3:
        raise RuntimeError("weather region/calendar shape mismatch")
    calendar = np.array([f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for y, m, d in dates], dtype="datetime64[D]")
    if len(calendar) < 1 or not np.all(np.diff(calendar) == np.timedelta64(1, "D")):
        raise RuntimeError("weather records must have a shared consecutive daily calendar")
    for key in ("prcp", "pet", "tmean"):
        value = arrays[key]
        if value.shape != (len(ids), len(dates)) or value.dtype != np.float64 or not np.isfinite(value).all():
            raise RuntimeError(f"invalid {key} weather values")
    if not set(manifest["withheld_catchments"]) <= set(ids.tolist()):
        raise RuntimeError("withheld catchments are missing from the weather archive")
    return arrays, manifest
