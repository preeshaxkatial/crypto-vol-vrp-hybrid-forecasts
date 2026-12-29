"""Inference utilities: QLIKE, Diebold-Mariano, Model Confidence Set, circular block bootstrap, Holm."""
import numpy as np
from scipy import stats

def qlike(rv, f):
    """QLIKE on variance scale; rv, f in annualised vol points."""
    r = np.maximum(np.asarray(rv, float) ** 2, 1e-6) / np.maximum(np.asarray(f, float) ** 2, 1e-6)
    return r - np.log(r) - 1.0

def dm_test(la, lb, lags=29):
    d = np.asarray(la) - np.asarray(lb); n = len(d); m = d.mean(); e = d - m
    s = e @ e / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    t = m / np.sqrt(max(s, 1e-14) / n)
    t *= np.sqrt((n + 1 - 2 + 0.0) / n)          # Harvey-Leybourne-Newbold (h=1 form)
    return t, 2 * stats.t.sf(abs(t), n - 1)

def block_idx(T, B, block, rng):
    nb = int(np.ceil(T / block)); st = rng.integers(0, T, (B, nb))
    return ((st[:, :, None] + np.arange(block)[None, None, :]) % T).reshape(B, -1)[:, :T]

def mcs(L, names, B=2000, block=30, seed=7):
    """Hansen-Lunde-Nason MCS, T_R range statistic, elimination by max studentised
    mean-relative loss. Returns dict of MCS p-values and a step log.
    p-value of the model eliminated at a step = running max of the step p-values."""
    rng = np.random.default_rng(seed); T, m = L.shape
    idx = block_idx(T, B, block, rng)
    Lb = np.stack([L[i].mean(0) for i in idx]); Lo = L.mean(0)
    act = list(range(m)); log = []; pmax = 0.0; pv = {}
    while len(act) > 1:
        k = len(act); S = Lb[:, act]; So = Lo[act]
        Dm = S[:, :, None] - S[:, None, :]; Do = So[:, None] - So[None, :]
        sd = Dm.std(0) + np.eye(k)
        TR = (np.abs(Do) / sd).max()
        tb = (np.abs(Dm - Do[None]) / sd[None]).max((1, 2))
        p = (tb >= TR).mean()
        ti = (Do / sd).max(1); e = int(np.argmax(ti))   # elimination rule paired with the range statistic: worst studentised pairwise gap
        pmax = max(pmax, p); pv[names[act[e]]] = pmax
        log.append(dict(step=m - k + 1, eliminated=names[act[e]], mean_loss=So[e], t_stat=ti[e], T_R=TR, p_step=p, mcs_p=pmax))
        act.pop(e)
    pv[names[act[0]]] = 1.0
    return pv, log

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

def sharpe(r, ann=365):
    s = np.std(r, ddof=1)
    return 0.0 if s < 1e-12 else np.mean(r) / s * np.sqrt(ann)

def sharpe_diff_pvalue(r1, r2, B=3000, block=30, seed=11):
    rng = np.random.default_rng(seed); idx = block_idx(len(r1), B, block, rng)
    obs = sharpe(r1) - sharpe(r2)
    bs = np.array([sharpe(r1[i]) - sharpe(r2[i]) for i in idx])
    return float(np.mean(np.abs(bs - bs.mean()) >= abs(obs)))

def sharpe_nw(r, lags=30, ann=365):
    """Sharpe with Newey-West long-run variance (daily P&L of a 30-day ladder is serially dependent)."""
    r = np.asarray(r, float); n = len(r); e = r - r.mean(); v = e @ e / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return r.mean() / np.sqrt(max(v, 1e-14)) * np.sqrt(ann)
