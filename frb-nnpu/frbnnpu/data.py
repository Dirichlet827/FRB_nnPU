"""Keep archival and recomputed features separate. Split by the original TNS name rule."""
import numpy as np
import pandas as pd

from . import FEATURES, ROOT
from .physics import DM_MIN, derive, redshift


def load(table):
    return pd.read_csv(ROOT / "data" / (table + ".csv"), float_precision="round_trip")


def prepare(obs, mode):
    columns = ["origin", "tns_name", "label", "peak_mhz", "dm_excess"]
    if "catalog1_flag" in obs:
        columns.append("catalog1_flag")
    base = obs[columns].copy()
    if mode == "paper":
        values = pd.DataFrame(dict(z=obs.paper_z, band_mhz=obs.paper_band_mhz,
                                   width_ms=10**obs.paper_log_width_ms,
                                   log_energy=obs.paper_log_energy,
                                   log_luminosity=obs.paper_log_luminosity,
                                   log_tb=obs.paper_log_tb, q=obs.peak_mhz/obs.paper_band_mhz))
    elif mode == "corrected":
        values = derive(obs, obs.dm_excess.map(redshift))
        values["at_z_floor"] = obs.dm_excess <= DM_MIN
    elif mode == "distance_only":
        # Isolate D_L and D_A without changing redshifts or rounded Q and width.
        values = derive(obs, obs.paper_z)
        values["width_ms"] = 10**obs.paper_log_width_ms
        values["band_mhz"] = obs.paper_band_mhz
        values["q"] = obs.peak_mhz / obs.paper_band_mhz
    else:
        raise ValueError(mode)
    return pd.concat([base, values], axis=1)


def inputs(df):
    x = df[list(FEATURES)].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite model input")
    return x


def samples(mode):
    train, full = [prepare(load(name), mode) for name in ("train", "catalog2")]
    full["in_test"] = ~full.tns_name.isin(train.tns_name)
    test = full.loc[full.in_test].copy()
    result = {"train": train, "test": test, "full": full}
    for (name, d), counts in zip(result.items(), [(519, 37), (2769, 32), (3270, 80)]):
        if (len(d), int(d.label.sum())) != counts or not d.label.isin([0, 1]).all():
            raise ValueError("Unexpected rows or labels for " + name)
    return result
