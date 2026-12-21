"""Extended tree features using downloaded UrbanEV public tables (price, volume, weather, network, POI)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "实验"))
from data import DATA, Panel
from improve20.extensions import prior_features
from improve20.trees import enriched_features
from tabular import features as base30
from tabular import NAMES as BASE30_NAMES


class ExtFeatures:
    def __init__(self, panel, *, published_price=False):
        self.panel = panel
        extra = DATA / "extra"
        zone_str = panel.zones.astype(str)
        self.priors = prior_features(panel)

        def load_matrix(name):
            d = pd.read_csv(extra / name, index_col=0, parse_dates=True)
            d = d[zone_str]
            if not d.index.equals(panel.time):
                d = d.reindex(panel.time)
            return d.to_numpy(dtype=np.float32)

        self.e_price = load_matrix("e_price.csv")
        self.s_price = load_matrix("s_price.csv")
        if not published_price:
            # Row j predicts hour j. Use only tariffs observed by hour j-1,
            # including in price changes, city means and rolling summaries.
            for rate in (self.e_price, self.s_price):
                rate[1:] = rate[:-1].copy()
        self.volume = load_matrix("volume.csv")
        self.duration = load_matrix("duration.csv")
        self.volume11 = load_matrix("volume-11kW.csv")

        def load_weather(name):
            d = pd.read_csv(extra / name)
            d["time"] = pd.to_datetime(d["time"], format="mixed")
            d = d.set_index("time").reindex(panel.time)
            return d

        self.wc = load_weather("weather_central.csv")
        self.wa = load_weather("weather_airport.csv")

        def load_square(name):
            d = pd.read_csv(extra / name)
            cols = d.columns.astype(str)
            # file columns already equal the 275 zone labels; assert order matches panel
            assert list(cols) == list(zone_str), f"{name} columns differ from panel zones"
            return d.to_numpy(dtype=np.float32)

        adj = load_square("adj.csv")
        dist = load_square("distance.csv")
        np.fill_diagonal(adj, 0)
        adj = (adj > 0).astype(np.float32)
        rows = adj.sum(1)
        W_adj = adj / np.maximum(rows[:, None], 1)
        d_km = dist / 1000.0
        wd = np.exp(-(d_km / 3.0) ** 2).astype(np.float32)
        np.fill_diagonal(wd, 0)
        # keep all zones within 10 km to avoid long tails
        wd = np.where(d_km <= 10.0, wd, 0).astype(np.float32)
        rs = wd.sum(1)
        W_dist = wd / np.maximum(rs[:, None], 1)
        r = panel.r.astype(np.float32)
        st = panel.state.astype(np.float32)
        prev_st = np.zeros_like(st)
        prev_st[1:] = st[:-1]
        onset = st * (1 - prev_st)
        self.nbr = {}
        for gname, W in (("adj", W_adj), ("dist", W_dist)):
            self.nbr[gname] = dict(
                rate=r @ W.T, onset=onset @ W.T, high=st @ W.T,
            )
        # POI counts by nearest station -> TAZ
        poi = pd.read_csv(extra / "poi.csv")
        info = pd.read_csv(DATA / "inf.csv")
        coords = np.radians(info[["latitude", "longitude"]].to_numpy())
        pcoords = np.radians(poi[["latitude", "longitude"]].to_numpy())
        from scipy.spatial import cKDTree
        tree = cKDTree(coords)
        _, nearest = tree.query(pcoords, k=1)
        zidx = np.searchsorted(panel.zones, info.TAZID.to_numpy())
        types = sorted(poi.primary_types.astype(str).unique())
        poi_z = np.zeros((len(panel.zones), len(types)), dtype=np.float32)
        for ti, tp in enumerate(types):
            m = poi.primary_types.astype(str).to_numpy() == tp
            np.add.at(poi_z[:, ti], zidx[nearest[m]], 1)
        self.poi_types = types
        self.poi_zone = poi_z

        # helper: past-24h mean excluding current t
        self._past24_cache = {}
        self._past_cache = {}

    def past24(self, arr):
        key = id(arr)
        if key not in self._past24_cache:
            pref = np.cumsum(arr, axis=0, dtype=np.float64)
            out = np.zeros_like(arr, dtype=np.float32)
            out[1:25] = pref[0:24] / 24.0
            out[25:] = (pref[24:-1] - pref[:-25]) / 24.0
            self._past24_cache[key] = (out, pref)
        return self._past24_cache[key]

    def past_mean(self, arr, k):
        key = (id(arr), k)
        if key not in self._past_cache:
            pref = np.concatenate([np.zeros((1, arr.shape[1]), dtype=np.float64),
                                   np.cumsum(arr, axis=0, dtype=np.float64)], axis=0)
            out = np.zeros_like(arr, dtype=np.float32)
            out[k:] = ((pref[k:arr.shape[0]] - pref[:arr.shape[0] - k]) / k).astype(np.float32)
            out[1:k] = (pref[1:k] / np.arange(1, k)[:, None]).astype(np.float32)
            self._past_cache[key] = out
        return self._past_cache[key]

    def past_std(self, arr, k):
        m = self.past_mean(arr, k)
        pref2 = np.concatenate([np.zeros((1, arr.shape[1]), dtype=np.float64),
                                np.cumsum(arr.astype(np.float64) ** 2, axis=0)], axis=0)
        s2 = np.zeros_like(arr, dtype=np.float32)
        s2[k:] = ((pref2[k:arr.shape[0]] - pref2[:arr.shape[0] - k]) / k).astype(np.float32)
        s2[1:k] = (pref2[1:k] / np.arange(1, k)[:, None]).astype(np.float32)
        return np.sqrt(np.maximum(s2 - m ** 2, 0.0)).astype(np.float32)

    def build(self, ids, groups):
        panel = self.panel
        if "base" in groups:
            X, names = enriched_features(panel, ids, self.priors)
            X = [X.astype(np.float32)]
            names = list(names)
        else:
            X, names = [], []
        t, z = np.divmod(ids, panel.nz)
        if "neural_ext" in groups:
            ep = self.e_price
            v, d = self.volume, self.duration
            vm, _ = self.past24(v)
            dm, _ = self.past24(d)
            epm, _ = self.past24(ep)
            city_v = v.mean(axis=1)
            city_d = d.mean(axis=1)
            lv1, ld1 = np.log1p(v[t - 1, z]), np.log1p(d[t - 1, z])
            feats = [
                ep[t, z], ep[t, z] - ep[t - 1, z], ep[t, z] - epm[t - 1, z],
                lv1, ld1, np.log1p(v[t - 3, z]), np.log1p(d[t - 3, z]),
                np.log1p(v[t - 24, z]), np.log1p(d[t - 24, z]),
                v[t - 1, z] / (vm[t - 1, z] + 1.0), d[t - 1, z] / (dm[t - 1, z] + 1.0),
                lv1 - np.log1p(v[t - 2, z]), ld1 - np.log1p(d[t - 2, z]),
                lv1 - np.log1p(v[t - 24, z]), ld1 - np.log1p(d[t - 24, z]),
                v[t - 1, z] / panel.capacity[z], d[t - 1, z] / panel.capacity[z],
                lv1 - ld1, np.log1p(v[t - 1, z] / np.maximum(d[t - 1, z], 1e-3)) - np.log1p(7.0),
                lv1 - np.log1p(city_v[t - 1]), ld1 - np.log1p(city_d[t - 1]),
            ]
            fnames = ["nx_ep", "nx_ep_diff1", "nx_ep_vs24", "nx_lv1", "nx_ld1",
                      "nx_lv3", "nx_ld3", "nx_lv24", "nx_ld24", "nx_v_ratio24",
                      "nx_d_ratio24", "nx_v_diff1", "nx_d_diff1", "nx_v_diff24",
                      "nx_d_diff24", "nx_v_per_cap", "nx_d_per_cap", "nx_v_minus_d",
                      "nx_power_dev", "nx_v_vs_city", "nx_d_vs_city"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "price" in groups:
            ep = self.e_price
            sp = self.s_price
            ep_mean24, ep_pref = self.past24(ep)
            sp_mean24, sp_pref = self.past24(sp)
            city_ep = ep.mean(axis=1)
            feats = [
                ep[t, z], sp[t, z], ep[t, z] + sp[t, z],
                ep[t, z] - ep[t - 1, z], ep[t, z] - ep[t - 24, z],
                ep[t, z] - ep_mean24[t, z], sp[t, z] - sp_mean24[t, z],
                ep[t, z] - city_ep[t],
            ]
            fnames = ["ep_t", "sp_t", "tot_price_t", "ep_diff1", "ep_diff24",
                      "ep_vs_mean24", "sp_vs_mean24", "ep_vs_city"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "vol_dur" in groups:
            v, d = self.volume, self.duration
            vm, _ = self.past24(v)
            dm, _ = self.past24(d)
            eps = 1e-3
            feats = [
                np.log1p(v[t - 1, z]), np.log1p(v[t - 2, z]), np.log1p(v[t - 24, z]),
                v[t - 1, z] / (vm[t - 1, z] + 1.0),
                np.log1p(d[t - 1, z]), d[t - 1, z] - d[t - 2, z],
                d[t - 1, z] / (dm[t - 1, z] + 1.0),
                (d[t - 1, z] / panel.capacity[z]) / (v[t - 1, z] + 1.0),
            ]
            fnames = ["vol_lag1", "vol_lag2", "vol_lag24", "vol_ratio24",
                      "dur_lag1", "dur_diff1", "dur_ratio24", "dur_per_vol"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "vol_dur2" in groups:
            v, d = self.volume, self.duration
            vm, _ = self.past24(v)
            dm, _ = self.past24(d)
            city_v = v.mean(axis=1, keepdims=True)
            city_d = d.mean(axis=1, keepdims=True)
            feats, fnames = [], []
            for lag in (1, 2, 3, 6, 12, 24):
                feats.append(np.log1p(v[t - lag, z]))
                fnames.append(f"v2_logv_lag{lag}")
                feats.append(np.log1p(d[t - lag, z]))
                fnames.append(f"v2_logd_lag{lag}")
            lv1 = np.log1p(v[t - 1, z])
            ld1 = np.log1p(d[t - 1, z])
            feats += [
                v[t - 1, z] / (vm[t - 1, z] + 1.0),
                d[t - 1, z] / (dm[t - 1, z] + 1.0),
                lv1 - np.log1p(v[t - 2, z]),
                ld1 - np.log1p(d[t - 2, z]),
                lv1 - np.log1p(v[t - 24, z]),
                ld1 - np.log1p(d[t - 24, z]),
                v[t - 1, z] / panel.capacity[z],
                d[t - 1, z] / panel.capacity[z],
                lv1 - ld1,
                lv1 - np.log1p(city_v[t - 1, 0]),
                ld1 - np.log1p(city_d[t - 1, 0]),
            ]
            fnames += ["v2_v_ratio24", "v2_d_ratio24", "v2_v_diff1", "v2_d_diff1",
                       "v2_v_diff24", "v2_d_diff24", "v2_v_per_cap", "v2_d_per_cap",
                       "v2_v_minus_d", "v2_v_vs_city", "v2_d_vs_city"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "v11" in groups:
            w = self.volume11
            v = self.volume
            wm, _ = self.past24(w)
            feats = [
                np.log1p(w[t - 1, z]), np.log1p(w[t - 2, z]), np.log1p(w[t - 6, z]),
                np.log1p(w[t - 24, z]), w[t - 1, z] / (wm[t - 1, z] + 1.0),
                w[t - 1, z] / (v[t - 1, z] + 1e-3),
                w[t - 1, z] / (v[t - 1, z] + 1e-3) - w[t - 24, z] / (v[t - 24, z] + 1e-3),
                np.log1p(w[t - 1, z]) - np.log1p(w[t - 2, z]),
                w[t - 1, z] / panel.capacity[z],
                np.log1p(w[t - 1, z]) - np.log1p(w.mean(axis=1))[t - 1],
            ]
            fnames = ["v11_log_lag1", "v11_log_lag2", "v11_log_lag6", "v11_log_lag24",
                      "v11_ratio24", "v11_share", "v11_share_diff24", "v11_diff1",
                      "v11_per_cap", "v11_vs_city"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "vol_dur3" in groups:
            v, d, w = self.volume, self.duration, self.volume11
            feats, fnames = [], []
            for k in (3, 6, 12, 24, 72, 168):
                mv = self.past_mean(v, k)
                md = self.past_mean(d, k)
                feats += [
                    np.log1p(mv[t - 1, z]), np.log1p(md[t - 1, z]),
                    v[t - 1, z] / (mv[t - 1, z] + 1.0),
                    d[t - 1, z] / (md[t - 1, z] + 1.0),
                ]
                fnames += [f"v3_logvm{k}", f"v3_logdm{k}", f"v3_vrm{k}", f"v3_drm{k}"]
            mv24 = self.past_mean(v, 24)
            md24 = self.past_mean(d, 24)
            sv24 = self.past_std(v, 24)
            sd24 = self.past_std(d, 24)
            lv1, ld1 = np.log1p(v[t - 1, z]), np.log1p(d[t - 1, z])
            # average charging power (kWh per plugged hour) and 11kW share trends
            pwr = v / np.maximum(d, 1e-3)
            pwrm, _ = self.past24(pwr)
            pw = pwr[t - 1, z]
            sh = w / (v + 1e-3)
            shm, _ = self.past24(sh)
            feats += [
                np.log1p(pw), pw - pwrm[t - 1, z], np.log1p(pw) - np.log1p(pwrm[t - 1, z]),
                np.log1p(v[t - 1, z]) - np.log1p(v[t - 3, z]),
                np.log1p(d[t - 1, z]) - np.log1p(d[t - 3, z]),
                np.log1p(v[t - 1, z]) - np.log1p(v[t - 6, z]),
                np.log1p(d[t - 1, z]) - np.log1p(d[t - 6, z]),
                (v[t - 1, z] - mv24[t - 1, z]) / (sv24[t - 1, z] + 1.0),
                (d[t - 1, z] - md24[t - 1, z]) / (sd24[t - 1, z] + 1.0),
                sh[t - 1, z], sh[t - 1, z] - shm[t - 1, z],
                np.log1p(v[t - 1, z]) - np.log1p(mv24[t - 1, z]),
                np.log1p(d[t - 1, z]) - np.log1p(md24[t - 1, z]),
            ]
            fnames += ["v3_pwr", "v3_pwr_vs24", "v3_logpwr_vs24",
                       "v3_v_diff3", "v3_d_diff3", "v3_v_diff6", "v3_d_diff6",
                       "v3_v_z24", "v3_d_z24", "v3_share", "v3_share_vs24",
                       "v3_logv_vs24", "v3_logd_vs24"]
            # city-level volume/duration momentum
            city_v = v.mean(axis=1)
            city_d = d.mean(axis=1)
            for k in (3, 24, 168):
                cm_v = self.past_mean(city_v[:, None], k)[:, 0]
                cm_d = self.past_mean(city_d[:, None], k)[:, 0]
                feats += [
                    city_v[t - 1] / (cm_v[t - 1] + 1.0), city_d[t - 1] / (cm_d[t - 1] + 1.0),
                ]
                fnames += [f"v3_cityv_rm{k}", f"v3_cityd_rm{k}"]
            feats += [
                np.log1p(city_v[t - 1]) - np.log1p(city_v[t - 2]),
                np.log1p(city_d[t - 1]) - np.log1p(city_d[t - 2]),
                np.log1p(v[t - 1, z]) - np.log1p(city_v[t - 1]),
                np.log1p(d[t - 1, z]) - np.log1p(city_d[t - 1]),
            ]
            fnames += ["v3_cityv_diff1", "v3_cityd_diff1", "v3_v_vs_cityv", "v3_d_vs_cityd"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "vol_extra" in groups:
            v, d = self.volume, self.duration
            cap = panel.capacity[z].astype(np.float32)
            r1 = panel.r[t - 1, z].astype(np.float32)
            r24 = panel.r[t - 24, z].astype(np.float32)
            lv1, ld1 = np.log1p(v[t - 1, z]), np.log1p(d[t - 1, z])
            lv7, ld7 = np.log1p(v[t - 168, z]), np.log1p(d[t - 168, z])
            vac = cap * (1.0 - r1) + 1.0
            occ = cap * r1 + 1.0
            vac24 = cap * (1.0 - r24) + 1.0
            pv, pd = v[t - 1, z] / vac, d[t - 1, z] / vac
            pv24 = v[t - 24, z] / vac24
            feats = [
                lv7, ld7, lv1 - lv7, ld1 - ld7,
                v[t - 1, z] / (v[t - 168, z] + 1.0),
                d[t - 1, z] / (d[t - 168, z] + 1.0),
                pv, pd, pv - pv24,
                v[t - 1, z] / occ, d[t - 1, z] / occ,
                lv1 - np.log1p(occ), ld1 - np.log1p(occ),
                (v[t - 1, z] - v[t - 2, z]) / cap,
                (d[t - 1, z] - d[t - 2, z]) / cap,
                ((v[t - 1, z] - v[t - 2, z]) - (v[t - 2, z] - v[t - 3, z])) / cap,
                ((d[t - 1, z] - d[t - 2, z]) - (d[t - 2, z] - d[t - 3, z])) / cap,
            ]
            fnames = ["ve_logv_lag7d", "ve_logd_lag7d", "ve_v_wow", "ve_d_wow",
                      "ve_v_wow_ratio", "ve_d_wow_ratio", "ve_v_press_vac",
                      "ve_d_press_vac", "ve_v_press_vac_diff24", "ve_v_per_occ",
                      "ve_d_per_occ", "ve_logv_vs_occ", "ve_logd_vs_occ",
                      "ve_v_diff1_cap", "ve_d_diff1_cap", "ve_v_accel_cap", "ve_d_accel_cap"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "vol_sel" in groups:
            v, d = self.volume, self.duration
            cap = panel.capacity[z].astype(np.float32)
            r1 = panel.r[t - 1, z].astype(np.float32)
            r24 = panel.r[t - 24, z].astype(np.float32)
            dm3 = self.past_mean(d, 3)
            dm6 = self.past_mean(d, 6)
            dm24 = self.past_mean(d, 24)
            vm3 = self.past_mean(v, 3)
            vm6 = self.past_mean(v, 6)
            vm24 = self.past_mean(v, 24)
            sd24 = self.past_std(d, 24)
            sv24 = self.past_std(v, 24)
            dcap1, vcap1 = d[t - 1, z] / cap, v[t - 1, z] / cap
            vac = cap * (1.0 - r1) + 1.0
            occ = cap * r1 + 1.0
            feats = [
                dcap1, vcap1,
                d[t - 1, z] / vac, v[t - 1, z] / vac,
                d[t - 1, z] / occ, v[t - 1, z] / occ,
                dm3[t - 1, z] / (dm24[t - 1, z] + 1.0),
                vm3[t - 1, z] / (vm24[t - 1, z] + 1.0),
                dm6[t - 1, z] / (dm24[t - 1, z] + 1.0),
                vm6[t - 1, z] / (vm24[t - 1, z] + 1.0),
                (d[t - 1, z] - d[t - 2, z]) / cap, (v[t - 1, z] - v[t - 2, z]) / cap,
                (d[t - 1, z] - d[t - 24, z]) / cap, (v[t - 1, z] - v[t - 24, z]) / cap,
                (dm3[t - 1, z] - dm24[t - 1, z]) / cap,
                (vm3[t - 1, z] - vm24[t - 1, z]) / cap,
                (d[t - 1, z] - dm24[t - 1, z]) / (sd24[t - 1, z] + 1.0),
                (v[t - 1, z] - vm24[t - 1, z]) / (sv24[t - 1, z] + 1.0),
                dcap1 - dm24[t - 1, z] / cap, vcap1 - vm24[t - 1, z] / cap,
                d[t - 1, z] / (d[t - 24, z] + 1.0), v[t - 1, z] / (v[t - 24, z] + 1.0),
            ]
            fnames = [
                "vs_dcap1", "vs_vcap1", "vs_d_press_vac", "vs_v_press_vac",
                "vs_d_press_occ", "vs_v_press_occ", "vs_d_short3", "vs_v_short3",
                "vs_d_short6", "vs_v_short6", "vs_dcap_diff1", "vs_vcap_diff1",
                "vs_dcap_diff24", "vs_vcap_diff24", "vs_d_slope3_24", "vs_v_slope3_24",
                "vs_d_z24", "vs_v_z24", "vs_dcap_vs_m24", "vs_vcap_vs_m24",
                "vs_d_ratio24", "vs_v_ratio24",
            ]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "vol_season" in groups:
            v, d = self.volume, self.duration
            cap = panel.capacity[None, :].astype(np.float64)
            hours = panel.time.hour.to_numpy()
            load_d = (d.astype(np.float64) / cap).astype(np.float32)
            load_v = (v.astype(np.float64) / cap).astype(np.float32)

            def expected_by_hour(arr):
                T, nz = arr.shape
                em = np.zeros_like(arr, dtype=np.float32)
                ev = np.zeros_like(arr, dtype=np.float32)
                for h in range(24):
                    rows = np.flatnonzero(hours == h)
                    if len(rows) <= 1:
                        continue
                    a = arr[rows].astype(np.float64)
                    cs = np.cumsum(a, axis=0)
                    cs2 = np.cumsum(a * a, axis=0)
                    cnt = np.arange(len(rows))[:, None]
                    mean = np.zeros_like(a)
                    var = np.zeros_like(a)
                    mean[1:] = cs[:-1] / cnt[1:]
                    var[1:] = cs2[:-1] / cnt[1:] - mean[1:] ** 2
                    em[rows] = mean.astype(np.float32)
                    ev[rows] = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
                return em, ev

            ed, ed_sd = expected_by_hour(load_d)
            ev, ev_sd = expected_by_hour(load_v)
            ld1, lv1 = load_d[t - 1, z], load_v[t - 1, z]
            ed1, ev1 = ed[t - 1, z], ev[t - 1, z]
            feats = [
                ed[t, z], ev[t, z], ed1, ev1,
                ed[t, z] - ed1, ev[t, z] - ev1,
                ld1 - ed1, lv1 - ev1,
                ld1 / (ed1 + 1e-3), lv1 / (ev1 + 1e-3),
                ld1 - ed[t, z], lv1 - ev[t, z],
                (ld1 - ed1) / (ed_sd[t - 1, z] + 1e-3),
                (lv1 - ev1) / (ev_sd[t - 1, z] + 1e-3),
            ]
            fnames = ["vsn_expd_t", "vsn_expv_t", "vsn_expd_l1", "vsn_expv_l1",
                      "vsn_expd_slope", "vsn_expv_slope", "vsn_d_dev", "vsn_v_dev",
                      "vsn_d_ratio", "vsn_v_ratio", "vsn_d_vs_t_exp", "vsn_v_vs_t_exp",
                      "vsn_d_z", "vsn_v_z"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "persist" in groups:
            r = panel.r.astype(np.float32)
            state = panel.state.astype(np.float32)
            T, Z = r.shape
            streak = np.zeros((T, Z), dtype=np.float32)
            exit_evt = np.zeros((T, Z), dtype=np.float32)
            for j in range(1, T):
                streak[j] = np.where(state[j] > 0, streak[j - 1] + 1.0, 0.0)
                exit_evt[j] = state[j - 1] * (1.0 - state[j])
            pref_state = np.concatenate([np.zeros((1, Z), dtype=np.float64),
                                         np.cumsum(state, axis=0, dtype=np.float64)], axis=0)
            pref_exit = np.concatenate([np.zeros((1, Z), dtype=np.float64),
                                        np.cumsum(exit_evt, axis=0, dtype=np.float64)], axis=0)
            full = (r >= 0.9999).astype(np.float64)
            pref_full = np.concatenate([np.zeros((1, Z), dtype=np.float64),
                                        np.cumsum(full, axis=0, dtype=np.float64)], axis=0)

            def past_sum(pref, k):
                out = np.zeros((T, Z), dtype=np.float32)
                out[k:] = (pref[k:T] - pref[:T - k]).astype(np.float32)
                return out

            hf6 = past_sum(pref_state, 6) / 6.0
            hf24 = past_sum(pref_state, 24) / 24.0
            hf72 = past_sum(pref_state, 72) / 72.0
            ex24 = past_sum(pref_exit, 24)
            ex72 = past_sum(pref_exit, 72)
            full24 = past_sum(pref_full, 24) / 24.0
            r1 = r[t - 1, z]
            rw = self.past_mean(r, 3)
            rw6 = self.past_mean(r, 6)
            feats = [
                streak[t - 1, z] / 24.0,
                hf6[t - 1, z], hf24[t - 1, z], hf72[t - 1, z],
                ex24[t - 1, z] / 24.0, ex72[t - 1, z] / 72.0, full24[t - 1, z],
                r1 - 0.8, r1 - r[t - 2, z], r1 - r[t - 4, z], r1 - r[t - 7, z],
                rw[t - 1, z], rw6[t - 1, z],
            ]
            fnames = ["ps_streak", "ps_hf6", "ps_hf24", "ps_hf72",
                      "ps_exit24", "ps_exit72", "ps_full24", "ps_r_above80",
                      "ps_rdiff1", "ps_rdiff3", "ps_rdiff6", "ps_rmean3", "ps_rmean6"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "r_season" in groups:
            rmat = panel.r.astype(np.float32)
            hours = panel.time.hour.to_numpy()
            T, Z = rmat.shape
            em = np.zeros_like(rmat)
            ev = np.zeros_like(rmat)
            for h in range(24):
                rows = np.flatnonzero(hours == h)
                if len(rows) <= 1:
                    continue
                a = rmat[rows].astype(np.float64)
                cs = np.cumsum(a, axis=0)
                cs2 = np.cumsum(a * a, axis=0)
                cnt = np.arange(len(rows))[:, None]
                mean = np.zeros_like(a)
                var = np.zeros_like(a)
                mean[1:] = cs[:-1] / cnt[1:]
                var[1:] = cs2[:-1] / cnt[1:] - mean[1:] ** 2
                em[rows] = mean.astype(np.float32)
                ev[rows] = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
            city = rmat.mean(axis=1)
            cm = np.zeros(T, dtype=np.float32)
            for h in range(24):
                rows = np.flatnonzero(hours == h)
                if len(rows) <= 1:
                    continue
                a = city[rows].astype(np.float64)
                cs = np.cumsum(a)
                cnt = np.arange(len(rows))
                m = np.zeros_like(a)
                m[1:] = cs[:-1] / cnt[1:]
                cm[rows] = m.astype(np.float32)
            r1 = rmat[t - 1, z]
            e1 = em[t - 1, z]
            feats = [
                em[t, z], r1 - e1, r1 / (e1 + 0.01),
                (r1 - e1) / (ev[t - 1, z] + 0.01),
                em[t, z] - e1, r1 - em[t, z],
                cm[t], city[t - 1] - cm[t - 1], city[t - 1] / (cm[t - 1] + 0.01),
            ]
            fnames = ["rs_exp_t", "rs_dev_l1", "rs_ratio_l1", "rs_z_l1",
                      "rs_slope_exp", "rs_dev_vs_t", "rs_city_exp_t",
                      "rs_city_dev_l1", "rs_city_ratio_l1"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "weather" in groups:
            wc, wa = self.wc, self.wa
            feats = [
                wc["T"].to_numpy()[t - 1], wc["U"].to_numpy()[t - 1],
                wc["nRAIN"].to_numpy()[t - 1], wc["Td"].to_numpy()[t - 1],
                wc["P"].to_numpy()[t - 1],
                wa["T"].to_numpy()[t - 1], wa["nRAIN"].to_numpy()[t - 1],
                wc["T"].to_numpy()[t - 1] - wc["T"].to_numpy()[t - 2],
            ]
            fnames = ["wc_T", "wc_U", "wc_rain", "wc_Td", "wc_P",
                      "wa_T", "wa_rain", "wc_T_diff1"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "network" in groups:
            feats = []
            fnames = []
            for gname in ("adj", "dist"):
                nr = self.nbr[gname]["rate"]
                no = self.nbr[gname]["onset"]
                nh = self.nbr[gname]["high"]
                feats += [
                    nr[t - 1, z], nr[t - 2, z], nr[t - 24, z],
                    no[t - 1, z], no[t - 2, z],
                    no[t - 1, z] + no[t - 2, z] + no[t - 3, z],
                    nh[t - 1, z], nr[t - 1, z] - nr[t - 2, z],
                    nr[t - 1, z] - panel.r[t - 1, z],
                ]
                fnames += [f"{gname}_rate1", f"{gname}_rate2", f"{gname}_rate24",
                           f"{gname}_onset1", f"{gname}_onset2", f"{gname}_onset3",
                           f"{gname}_high1", f"{gname}_delta1", f"{gname}_diff_own"]
            X.append(np.column_stack(feats).astype(np.float32))
            names += fnames
        if "poi" in groups:
            pz = self.poi_zone
            tot = pz.sum(1) + 1.0
            feats = [np.log1p(pz[:, k]) for k in range(pz.shape[1])]
            names += [f"poi_{tp}_count" for tp in self.poi_types]
            feats.append(np.log1p(tot - 1))
            names.append("poi_total")
            for k in range(pz.shape[1]):
                feats.append(pz[:, k] / tot)
                names.append(f"poi_{self.poi_types[k]}_share")
            arr = np.column_stack(feats).astype(np.float32)[z]
            X.append(arr)
        out = np.hstack(X)
        return out, names
