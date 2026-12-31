"""Formula discovery with held-out selection, arbitrage admissibility and control arms.

Strikes of every slice are split 60/20/20 into fit / select / test. All formulas with up to
`max_terms` primitives are fitted on `fit`, compared on `select` and reported on `test`
(never used to choose). Candidates that violate static arbitrage are refitted with a penalty
on the violating slices before comparison. From the one table we read off each arm:
exhaustive search, KAN shortlist, random shortlist (all shortlists, exactly) and
exhaustive with SVI's own primitive removed.
"""
import multiprocessing as mp
import time
from itertools import combinations
import numpy as np
from . import model as M, extract as X, fit as L
from .finance import arbitrage_report
from .parallel import fork_context

TIE = 1.02          # median paired select-loss ratio that counts as a tie
FLOOR = 1e-6        # vol-RMSE floor so exact fits (1e-10 vs 1e-11) compare as equal


def split(data, seed=123, frac=(0.6, 0.2)):
    """Per-slice strike split into (fit, select, test) masks."""
    rng = np.random.default_rng(seed)
    n = data["mask"].sum(1)[:, None]
    rank = np.where(data["mask"], rng.uniform(size=data["mask"].shape), 2.0).argsort(1).argsort(1)
    a = np.floor((1 - frac[0] - frac[1]) * n + 0.5)          # test count
    b = np.floor(frac[1] * n + 0.5)                           # select count
    test = data["mask"] & (rank < a)
    sel = data["mask"] & (rank >= a) & (rank < a + b)
    return tuple(dict(data, mask=m) for m in (data["mask"] & ~test & ~sel, sel, test))


def subset(data, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(data["theta"]) else v) for k, v in data.items()}


def slice_rmse(fam, p, d):
    r = (np.sqrt(np.maximum(fam.fn(d["z"], p), 1e-8)) - np.sqrt(np.where(d["mask"], d["y"], 1))) * d["mask"]
    n = d["mask"].sum(1)
    return np.where(n > 0, np.sqrt((r ** 2).sum(1) / np.maximum(n, 1)), np.nan)


def violations(fam, p, theta):
    rep = arbitrage_report(lambda z: fam.fn(z, p), theta)
    return (rep["min_g"] < -1e-4) | (rep["lee"] > 2) | ~rep["positive"]


def fit_candidate(terms, fit_d, constrain=True, lam=100.0):
    """Varpro fit; slices that violate arbitrage are refitted under the penalty."""
    fam = X.family(terms)
    p = X.varpro_fit(terms, fit_d)
    bad = violations(fam, p, fit_d["theta"])
    raw = float(bad.mean())
    if constrain and bad.any():
        p, bad = L.constrain(fam, p, fit_d, violations)
    return fam, p, raw, float(bad.mean())


_JOB = {}


def _score(terms):
    fit_d, sel_d, test_d = _JOB["data"]
    with np.errstate(all="ignore"):
        fam, p, raw, left = fit_candidate(terms, fit_d)
        sel, test = slice_rmse(fam, p, sel_d), slice_rmse(fam, p, test_d)
    return dict(terms=list(terms), n_params=X.n_params(terms), complexity=X.complexity(terms),
                select_rmse=float(np.nanmedian(sel)), test_rmse=float(np.nanmedian(test)),
                viol_unconstrained=raw, viol=left, formula=X.formula(terms), _sel=sel)


def score_all(terms_list, fit_d, sel_d, test_d, workers=1):
    _JOB["data"] = (fit_d, sel_d, test_d)
    if workers > 1:          # fork: the data is inherited, not pickled; children use numpy only
        with fork_context().Pool(workers) as pool:
            return pool.map(_score, terms_list, chunksize=1)
    return [_score(t) for t in terms_list]


def choose(rows):
    """Among formulas tied with the best admissible one: fewest params, fewest violations, loss."""
    lowest = min(r["viol"] for r in rows)
    ok = [r for r in rows if r["viol"] <= lowest + 0.01]
    best = min(ok, key=lambda r: r["select_rmse"])
    ratio = lambda r: float(np.nanmedian((r["_sel"] + FLOOR) / (best["_sel"] + FLOOR)))
    tied = [r for r in ok if ratio(r) <= TIE]
    pick = min(tied, key=lambda r: (r["n_params"], round(r["viol"], 3), r["select_rmse"]))
    return pick, [r["terms"] for r in tied]


def arms(rows, ranked, k=4):
    """What each search strategy would have chosen, from the same table of fits."""
    within = lambda s: [r for r in rows if set(r["terms"]) <= set(s)]
    out = {}
    for name, sub in (("exhaustive", rows), ("kan_top%d" % k, within(ranked[:k])),
                      ("no_hyp", [r for r in rows if "hyp" not in r["terms"]])):
        pick, tied = choose(sub)
        out[name] = dict(terms=pick["terms"], test_rmse=pick["test_rmse"], viol=pick["viol"], tied=tied)
    picks = [sorted(choose(within(s))[0]["terms"]) for s in combinations(sorted(ranked), k)]
    target = sorted(out["exhaustive"]["terms"])
    out["random_top%d" % k] = dict(p_same_as_exhaustive=float(np.mean([p == target for p in picks])))
    return out


def discover(data, cfg=None, max_terms=3, n_eval=200, k=4, device=None, seed=0, verbose=False, use_kan=True, workers=1):
    cfg = cfg or M.Config(seed=seed)
    t0 = time.time()
    fit_d, sel_d, test_d = split(data, seed=1000 + seed)
    imp, kan_rmse, model = {t: 0.0 for t in cfg.terms}, None, None
    if use_kan:
        model, _ = M.train(fit_d, cfg, device=device, verbose=verbose)
        imp = M.edge_importance(model, fit_d)
        import torch
        dev = next(model.parameters()).device
        with torch.no_grad():
            raw = model.params_from(model.features(fit_d["z"], fit_d["y"], fit_d["mask"], fit_d["theta"]).to(dev))
            pred = model(raw, torch.as_tensor(test_d["z"], dtype=torch.float32, device=dev)).cpu().numpy()
        r = (np.sqrt(np.maximum(pred, 1e-8)) - np.sqrt(np.where(test_d["mask"], test_d["y"], 1))) * test_d["mask"]
        kan_rmse = float(np.nanmedian(np.sqrt((r ** 2).sum(1) / np.maximum(test_d["mask"].sum(1), 1))))
    t_train = time.time() - t0
    ranked = sorted((t for t in cfg.terms), key=lambda t: -imp[t])
    idx = np.random.default_rng(seed).permutation(len(data["theta"]))[:n_eval]
    t1 = time.time()
    rows = score_all(list(X.candidates(ranked, max_terms)), *(subset(d, idx) for d in (fit_d, sel_d, test_d)), workers=workers)
    t_search = time.time() - t1
    a = arms(rows, ranked, k)
    pick, tied = choose(rows)
    for r in rows:
        del r["_sel"]
    return dict(model=model, importance=imp, ranked=ranked, rows=rows, chosen=pick, tied=tied, arms=a,
                kan_test_rmse=kan_rmse, t_train=t_train, t_search=t_search, t_total=time.time() - t0)
