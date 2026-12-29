"""Ex-ante walk-forward forecasts for all eleven models of the paper (physical measure; no implied volatility input).

Usage: python3 forecast_full.py ASSET DATA_DIR OUT_DIR [--only econ|dl] [--seeds 5]
Every model is refit every 30 days using only rows whose 30-day forward target is realised at the refit date
(purge = 30 days). Components are produced from 1 Sep 2020 so that the hybrids have an out-of-sample history.
All forecasts are expected 30-day variance, reported as annualised volatility points sqrt(V).
"""
import numpy as np, pandas as pd, sys, os, pickle, time, warnings
from numba import njit
from arch import arch_model
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
BLOCK, PURGE, LO, WIN = 30, 30, 60, 30
FIRST, GSTART = pd.Timestamp("2020-09-01"), pd.Timestamp("2020-06-01")
ANN = 365.0


def load(asset, data_dir):
    d = pd.read_csv(f"{data_dir}/panel_{asset}.csv", parse_dates=["date"]).reset_index(drop=True)
    d["rp"] = d.log_ret.fillna(0.0) * 100.0                                  # daily return in percent
    pk = (np.log(d.high / d.low) ** 2) / (4 * np.log(2)) * ANN * 1e4      # annualised Parkinson variance, vol-points^2
    d["pk1"] = np.maximum(pk, 1.0)
    d["xd"] = np.log(d.pk1); d["xw"] = np.log(d.pk1.rolling(5).mean()); d["xm"] = np.log(d.pk1.rolling(22).mean())
    d["f1"] = np.log(d.pk1)
    d["f2"] = np.log(np.maximum(d.rv30_trailing ** 2, 1.0))
    d["f3"] = np.log(np.maximum(d.log_ret ** 2 * ANN * 1e4, 1.0))
    d["ly"] = np.log(d.rv30_forward ** 2)                              # log forward variance (target)
    return d


# ---------------------------------------------------------------- GARCH / GJR (closed-form multi-step forecast)
def garch_block(rp, g0, c, e, o):
    am = arch_model(rp[g0:c], vol="GARCH", p=1, o=o, q=1, mean="Zero", dist="normal", rescale=False)
    pr = am.fit(disp="off", options={"maxiter": 300}).params
    w, a, b = pr["omega"], pr["alpha[1]"], pr["beta[1]"]; g = pr["gamma[1]"] if o else 0.0
    pers = min(a + g / 2 + b, 0.9995); vinf = w / (1 - pers)
    s2 = np.var(rp[g0:c]); out = np.full(e - c, np.nan)
    for t in range(g0, e):                                             # s2 is sigma^2_t; update with r_t
        s2 = w + (a + g * (rp[t] < 0)) * rp[t] ** 2 + b * s2           # sigma^2_{t+1}
        if t >= c:
            avg = vinf + (s2 - vinf) * (1 - pers ** 30) / (30 * (1 - pers))
            out[t - c] = np.sqrt(max(avg, 1e-8) * ANN)
    return out


# ---------------------------------------------------------------- two-state Markov-switching GJR (Haas, Mittnik, Paolella 2004)
@njit(cache=True)
def msg_run(r, w0, w1, a, g, b, p00, p11, h0):
    T = r.shape[0]; ll = 0.0
    pi = np.empty((T, 2)); hn = np.empty((T, 2))
    h = np.array([h0, h0]); pp = np.array([(1 - p11) / (2 - p00 - p11), (1 - p00) / (2 - p00 - p11)])
    w = np.array([w0, w1])
    for t in range(T):
        f0 = np.exp(-0.5 * r[t] ** 2 / h[0]) / np.sqrt(2 * np.pi * h[0])
        f1 = np.exp(-0.5 * r[t] ** 2 / h[1]) / np.sqrt(2 * np.pi * h[1])
        j0 = pp[0] * f0; j1 = pp[1] * f1; s = j0 + j1 + 1e-300
        ll += np.log(s); pi[t, 0] = j0 / s; pi[t, 1] = j1 / s
        ind = 1.0 if r[t] < 0 else 0.0
        h[0] = w[0] + (a + g * ind) * r[t] ** 2 + b * h[0]
        h[1] = w[1] + (a + g * ind) * r[t] ** 2 + b * h[1]
        hn[t, 0] = h[0]; hn[t, 1] = h[1]
        pp[0] = pi[t, 0] * p00 + pi[t, 1] * (1 - p11); pp[1] = pi[t, 0] * (1 - p00) + pi[t, 1] * p11
    return ll, pi, hn


@njit(cache=True)
def msg_fc30(pi, hn, w0, w1, a, g, b, p00, p11):
    P = np.array([[p00, 1 - p00], [1 - p11, p11]]); w = np.array([w0, w1])
    st = pi.copy(); E = hn.copy(); tot = 0.0; k = a + g / 2
    for j in range(30):
        st = st @ P                                                    # state distribution at t+j+1
        v = st[0] * E[0] + st[1] * E[1]; tot += v
        E = w + k * v + b * E
    return tot / 30.0


def fit_msg(rp_win):
    v = np.var(rp_win); best = None
    def nll(th):
        w0, w1, a, g, b, p00, p11 = th
        if a + g / 2 + b > 0.9995: return 1e8 + 1e6 * (a + g / 2 + b)
        return -msg_run(rp_win, w0, w1, a, g, b, p00, p11, v)[0]
    for (f0, f1, pr0) in [(0.5, 2.0, 0.97), (0.3, 4.0, 0.95), (0.8, 1.5, 0.98)]:
        x0 = np.array([v * (1 - .93) * f0, v * (1 - .93) * f1, 0.05, 0.05, 0.85, pr0, pr0])
        bnd = [(1e-4, 50), (1e-4, 100), (0, .6), (0, .6), (0, .999), (.90, .999), (.90, .999)]
        try:
            r = minimize(nll, x0, method="L-BFGS-B", bounds=bnd, options={"maxiter": 300})
            if best is None or r.fun < best.fun: best = r
        except Exception:
            pass
    th = best.x.copy()
    if th[0] > th[1]:                                                   # regime 1 = turbulent (higher intercept)
        th[[0, 1]] = th[[1, 0]]; th[[5, 6]] = th[[6, 5]]
    return th, v


def msg_block(rp, c, e):
    s = max(0, c - 1000); th, v = fit_msg(rp[s:c].astype(np.float64))
    w0, w1, a, g, b, p00, p11 = th
    ll, pi, hn = msg_run(rp[s:e].astype(np.float64), w0, w1, a, g, b, p00, p11, v)
    out = np.full(e - c, np.nan); pt = np.full(e - c, np.nan)
    for t in range(c - s, e - s):
        out[t - (c - s)] = np.sqrt(max(msg_fc30(pi[t], hn[t], w0, w1, a, g, b, p00, p11), 1e-8) * ANN)
        pt[t - (c - s)] = pi[t, 1]
    return out, pt, th


# ---------------------------------------------------------------- deep nets
def make_nets():
    import torch, torch.nn as nn
    class GRUNet(nn.Module):
        def __init__(s):
            super().__init__(); s.g = nn.GRU(3, 32, batch_first=True); s.d = nn.Dropout(0.2); s.o = nn.Linear(32, 1)
        def forward(s, x): return s.o(s.d(s.g(x)[0][:, -1])).squeeze(-1)
    class TDNNNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.c = nn.Sequential(nn.Conv1d(3, 16, 3, padding=1, dilation=1), nn.ReLU(), nn.Conv1d(16, 32, 3, padding=2, dilation=2), nn.ReLU(),
                                nn.Conv1d(32, 32, 3, padding=4, dilation=4), nn.ReLU())
            s.d = nn.Dropout(0.2); s.o = nn.Linear(32, 1)
        def forward(s, x): return s.o(s.d(s.c(x.transpose(1, 2))[:, :, -1])).squeeze(-1)
    return GRUNet, TDNNNet


def train_net(Net, Xtr, ytr, Xva, yva, seed, epochs=60, patience=6, lr=0.002, bs=64):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=lr); lossf = nn.MSELoss()
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    Xv = torch.tensor(Xva) if Xva is not None else None; yv = torch.tensor(yva) if yva is not None else None
    best, bs_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]; opt.zero_grad(); l = lossf(net(Xt[idx]), yt[idx]); l.backward(); opt.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad(): vl = lossf(net(Xv), yv).item()
            if vl < best - 1e-5: best, bad = vl, 0; bs_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience: break
    if bs_state is not None: net.load_state_dict(bs_state)
    net.eval(); return net


def dl_block(d, W, c, e, seeds, nets):
    import torch
    tr = np.arange(LO, c - PURGE + 1); tr = tr[~np.isnan(d.ly.values[tr])]
    ly = d.ly.values; F = d[["f1", "f2", "f3"]].values
    mu, sd = F[LO - WIN:c].mean(0), F[LO - WIN:c].std(0) + 1e-9
    ym, ys = ly[tr].mean(), ly[tr].std() + 1e-9
    Xall = ((W - mu) / sd).astype(np.float32); z = ((ly - ym) / ys).astype(np.float32)
    nv = max(int(0.15 * len(tr)), 20)
    if len(tr) - nv - PURGE >= 60: trn, val = tr[:-(nv + PURGE)], tr[-nv:]
    else: trn, val = tr, None
    out = {}
    for name, Net in nets.items():
        pv, pt = [], []
        for s in range(seeds):
            net = train_net(Net, Xall[trn], z[trn], Xall[val] if val is not None else None, z[val] if val is not None else None, 1000 * s + c)
            with torch.no_grad():
                pt.append(net(torch.tensor(Xall[c:e])).numpy())
                if val is not None: pv.append(net(torch.tensor(Xall[val])).numpy())
        zt = np.mean(pt, 0) * ys + ym
        s2 = np.var(ly[val] - (np.mean(pv, 0) * ys + ym)) if val is not None else np.var(ly[tr]) * 0.5
        out[name] = np.sqrt(np.exp(zt + s2 / 2))
    return out


def run(asset, data_dir, out_dir, only=None, seeds=5):
    d = load(asset, data_dir); T = len(d); rp = d.rp.values
    i0 = int(np.argmax((d.date >= FIRST).values)); g0 = int(np.argmax((d.date >= GSTART).values))
    ck = f"{out_dir}/ckpt_{asset}_{only or 'all'}.pkl"
    res = pickle.load(open(ck, "rb")) if os.path.exists(ck) else {}
    # raw 30-day windows of features: W[t] = F[t-29..t]
    F = d[["f1", "f2", "f3"]].values
    W = np.full((T, WIN, 3), np.nan)
    for t in range(WIN - 1, T): W[t] = F[t - WIN + 1:t + 1]
    nets = None
    for c in range(i0, T, BLOCK):
        e = min(c + BLOCK, T)
        if c in res: continue
        t0 = time.time(); r = {}
        if only in (None, "econ"):
            tr = np.arange(LO, c - PURGE + 1); tr = tr[~np.isnan(d.ly.values[tr])]
            A = np.c_[np.ones(len(tr)), d[["xd", "xw", "xm"]].values[tr]]
            b = np.linalg.lstsq(A, d.ly.values[tr], rcond=None)[0]; s2 = np.var(d.ly.values[tr] - A @ b)
            Ap = np.c_[np.ones(e - c), d[["xd", "xw", "xm"]].values[c:e]]
            r["HAR-RV"] = np.sqrt(np.exp(Ap @ b + s2 / 2))
            r["GARCH"] = garch_block(rp, g0, c, e, 0); r["GJR"] = garch_block(rp, g0, c, e, 1)
            r["MS-GJR"], r["P_turb"], r["ms_params"] = msg_block(rp, c, e)
        if only in (None, "dl"):
            if nets is None:
                import torch; torch.set_num_threads(1); GRUNet, TDNNNet = make_nets(); nets = {"GRU": GRUNet, "TDNN": TDNNNet}
            r.update(dl_block(d, W, c, e, seeds, nets))
        res[c] = r; pickle.dump(res, open(ck, "wb"))
        print(asset, only, d.date[c].date(), f"{time.time() - t0:.0f}s", flush=True)
    return d, res


def assemble(asset, data_dir, out_dir):
    d = load(asset, data_dir); T = len(d); P = pd.DataFrame({"date": d.date})
    cols = {}
    for part in ["econ", "dl"]:
        p = f"{out_dir}/ckpt_{asset}_{part}.pkl"
        if not os.path.exists(p): continue
        for c, r in pickle.load(open(p, "rb")).items():
            for k, v in r.items():
                if k == "ms_params": continue
                cols.setdefault(k, np.full(T, np.nan))[c:c + len(v)] = v
    for k, v in cols.items(): P[k] = v
    return d, P


if __name__ == "__main__":
    asset, dd, od = sys.argv[1:4]; only = None; seeds = 5
    if "--only" in sys.argv: only = sys.argv[sys.argv.index("--only") + 1]
    if "--seeds" in sys.argv: seeds = int(sys.argv[sys.argv.index("--seeds") + 1])
    os.makedirs(od, exist_ok=True); run(asset, dd, od, only, seeds)
