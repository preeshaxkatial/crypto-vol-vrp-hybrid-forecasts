"""Stage 2: hybrids (Random Forest, MR's design) and linear (NNLS) stacks built from purged, out-of-sample component forecasts.
Usage: python3 hybrids.py ASSET DATA_DIR FC_DIR  -> writes FC_DIR/forecasts_ASSET.csv (all models, annualised vol points)."""
import numpy as np, pandas as pd, sys, warnings
from scipy.optimize import nnls
from sklearn.ensemble import RandomForestRegressor
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import forecast_full as ff
warnings.filterwarnings("ignore")
PURGE, BLOCK, MINROWS = 30, 30, 100


def walk(P, d, spec, kind):
    """spec: list of (column, transform) inputs; kind: 'rf' or 'nnls'. Returns a series of sigma forecasts."""
    T = len(P); ly = d.ly.values; out = np.full(T, np.nan)
    X = np.column_stack([np.log(P[c].values ** 2) if tf == "log" else P[c].values for c, tf in spec])
    ok = ~np.isnan(X).any(1); first = int(np.argmax(ok))
    i0 = int(np.argmax((d.date >= ff.FIRST).values))
    for c in range(i0, T, BLOCK):
        e = min(c + BLOCK, T)
        tr = np.arange(first, c - PURGE + 1); tr = tr[ok[tr] & ~np.isnan(ly[tr])]
        if len(tr) < MINROWS or not ok[c:e].all(): continue
        if kind == "rf":
            rf = RandomForestRegressor(300, max_depth=4, min_samples_leaf=10, bootstrap=True, oob_score=True, random_state=c, n_jobs=2)
            rf.fit(X[tr], ly[tr]); res = ly[tr] - rf.oob_prediction_
            res = res[~np.isnan(res)]; smear = np.mean(np.exp(res))                 # Duan (1983) smearing
            out[c:e] = np.sqrt(np.exp(rf.predict(X[c:e])) * smear)
        else:
            A = np.c_[np.ones(len(tr)), X[tr]]
            w, _ = nnls(np.c_[A[:, :1], -A[:, :1], A[:, 1:]], ly[tr]); b = np.r_[w[0] - w[1], w[2:]]
            s2 = np.var(ly[tr] - A @ b)
            out[c:e] = np.sqrt(np.exp(np.c_[np.ones(e - c), X[c:e]] @ b + s2 / 2))
    return out


def build(asset, data_dir, fc_dir):
    d, P = ff.assemble(asset, data_dir, fc_dir)
    P["Naive"] = d.rv30_trailing.values; P["DVOL"] = d.dvol_close.values
    P["y"] = d.rv30_forward.values; P["rv30_trailing"] = d.rv30_trailing.values; P["close"] = d.close.values
    for dl in ["GRU", "TDNN"]:
        P[f"{dl}-GJR"] = walk(P, d, [(dl, "log"), ("GJR", "log")], "rf")
        P[f"{dl}-MS-GJR"] = walk(P, d, [(dl, "log"), ("MS-GJR", "log"), ("P_turb", "raw")], "rf")
        P[f"{dl}-GJR (linear)"] = walk(P, d, [(dl, "log"), ("GJR", "log")], "nnls")
        P[f"{dl}-MS-GJR (linear)"] = walk(P, d, [(dl, "log"), ("MS-GJR", "log")], "nnls")
    # forecast combination that uses DVOL as an input (reported separately; not part of the eleven models)
    P["HAR+DVOL"] = walk(P, d, [("HAR-RV", "log"), ("DVOL", "log")], "nnls")
    P.to_csv(f"{fc_dir}/forecasts_{asset}.csv", index=False)
    return P


if __name__ == "__main__":
    build(*sys.argv[1:4])
