"""Does the composition model pick two hyperbolae when the linear term is optional? Pre-mid-2025 NIFTY / BANKNIFTY only.

Uses the current NestedComp (no built-in linear term; `lin` is one of the choices), two units, six seeds,
with the diversity penalty on (default) and off. Nothing from 2026 is read.
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import Counter
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from smilekan import data as R, runlog
from smilekan.experiments import nested_comp as K

warnings.filterwarnings("ignore")
torch.set_num_threads(1)


def main():
    sym, lam = sys.argv[1], float(sys.argv[2])
    data = R.load_slices(sym)
    d = R.subset(data, R.day_split(data)["train"])
    picks = []
    for seed in range(6):
        cfg = K.NestedCompConfig(units=2, seed=seed, lam_diversity=lam) if lam >= 0 else K.NestedCompConfig(units=2, seed=seed)
        m = K.train(d, cfg, device="cpu")
        picks.append(" + ".join(sorted(K.name(c) for c in m.chosen())))
        print(sym, lam, seed, picks[-1], flush=True)
    res = dict(symbol=sym, lam_diversity=cfg.lam_diversity, train_smiles=int(len(d["theta"])),
               last_date=str(d["date"].max()), picks=dict(Counter(picks)))
    out = ROOT / "results/practical"; out.mkdir(exist_ok=True)
    (out / f"composition_{sym}_{'on' if lam < 0 else 'off'}.json").write_text(json.dumps(res, indent=1))
    runlog.log("composition_clean", dict(symbol=sym, lam_diversity=cfg.lam_diversity), res)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
