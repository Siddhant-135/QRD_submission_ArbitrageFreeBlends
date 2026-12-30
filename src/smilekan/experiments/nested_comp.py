"""NestedComp: soft selection over a fixed dictionary of nested function compositions.

    y(z) = c0 + c1 z + sum_h c_h * outer_h( inner_h((z - m_h)/s_h) )

The choice of (inner, outer) per unit is shared by all slices and learned by gradient through an
annealed softmax; c, m, s are per slice, from the encoder/head hypernetwork. No composed shape is
supplied: SVI's sqrt(u^2+1) has to be assembled from inner 'square' and outer 'sqrt'.
The formula is read straight off the trained network (argmax per unit), with no subset search.
"""
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

# inner edges: (torch, numpy, positive output?)
INNER = {
    "lin": (lambda u: u, lambda u: u, False),
    "square": (lambda u: u * u + 1, lambda u: u * u + 1, True),
    "expo": (lambda u: 1 + torch.exp(u.clamp(max=12)), lambda u: 1 + np.exp(np.minimum(u, 12)), True),
}
# outer edges: (torch, numpy, needs positive input?)
OUTER = {
    "id": (lambda v: v, lambda v: v, False),
    "sqrt": (torch.sqrt, np.sqrt, True),
    "log": (torch.log, np.log, True),
    "recip": (lambda v: 1 / v, lambda v: 1 / v, True),
    "rsqrt": (lambda v: 1 / torch.sqrt(v), lambda v: 1 / np.sqrt(v), True),
    "tanh": (torch.tanh, np.tanh, False),
    "atan": (torch.atan, np.arctan, False),
    "gauss": (lambda v: torch.exp(-v.clamp(-30, 30) ** 2), lambda v: np.exp(-np.clip(v, -30, 30) ** 2), False),
}


def valid_pairs():
    out = []
    for i, (_, _, pos) in INNER.items():
        for o, (_, _, need) in OUTER.items():
            if need and not pos:
                continue
            if o == "id" and i != "lin":      # u^2 grows too fast in the wings; 1+exp duplicates softplus poorly
                continue
            if i != "lin" and o in ("tanh", "atan", "gauss"):
                continue
            out.append((i, o))
    return out


PAIRS = valid_pairs()


def name(pair):
    if pair == ("lin", "id"):
        return "lin"
    return f"{pair[1]}({pair[0]})"


@dataclass
class NestedCompConfig:
    units: int = 2
    code_dim: int = 8
    hidden: int = 96
    epochs: int = 300
    batch: int = 256
    lr: float = 5e-3
    tau_end: float = 0.05
    lam_entropy: float = 0.02
    lam_diversity: float = 0.05
    hard_start: float = 0.8
    seed: int = 0


class NestedComp(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("grid", torch.linspace(-3.5, 2.5, 25))
        h, H = cfg.hidden, cfg.units
        self.encoder = nn.Sequential(nn.Linear(51, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, cfg.code_dim))
        self.head = nn.Sequential(nn.Linear(cfg.code_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1 + 3 * H))
        # One free score per valid composition. The legacy factorized inner+outer score could not express
        # interaction preferences and is intentionally not checkpoint-compatible with this corrected model.
        self.pair_logits = nn.Parameter(0.01 * torch.randn(H, len(PAIRS)))
        u = torch.linspace(-3.5, 2.5, 257)
        inner = {k: f(u) for k, (f, _, _) in INNER.items()}
        candidates = torch.stack([OUTER[o][0](inner[i]) for i, o in PAIRS], -1)
        center = candidates.mean(0)
        scale = torch.sqrt(((candidates - center) ** 2).mean(0)).clamp_min(1e-4)
        self.register_buffer("pair_center", center)
        self.register_buffer("pair_scale", scale)
        with torch.no_grad():
            self.head[-1].weight *= 0.1
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = 1.0

    from_features = None

    def features(self, data):
        z, y, mask, theta = data["z"], data["y"], data["mask"], data["theta"]
        g = self.grid.cpu().numpy()
        out = np.zeros((len(theta), 51), np.float32)
        for i in range(len(theta)):
            o = np.argsort(z[i][mask[i]])
            zi, yi = z[i][mask[i]][o], y[i][mask[i]][o]
            out[i, :25] = np.sqrt(np.interp(g, zi, yi)) - 1
            out[i, 25:50] = (g >= zi[0]) & (g <= zi[-1])
        out[:, 50] = np.log(theta) / 5
        return torch.from_numpy(out)

    def pair_probs(self, tau):
        return torch.softmax(self.pair_logits / tau, -1)

    def forward(self, feats, z, tau, hard=False):
        H = self.cfg.units
        raw = self.head(self.encoder(feats))
        c = raw[:, 1:1 + H]
        m = 3 * torch.tanh(raw[:, 1 + H:1 + 2 * H] / 3)
        s = tF.softplus(raw[:, 1 + 2 * H:] + 0.5) + 0.1
        pi = self.pair_probs(tau)
        if hard:
            one_hot = tF.one_hot(pi.argmax(-1), len(PAIRS)).float()
            pi = one_hot + pi - pi.detach()  # hard forward choice, soft straight-through gradient
        y = raw[:, :1]
        for h in range(H):
            u = (z - m[:, h:h + 1]) / s[:, h:h + 1]
            inner = {k: f(u) for k, (f, _, _) in INNER.items()}
            vals = torch.stack([OUTER[o][0](inner[i]) for i, o in PAIRS], -1)
            vals = (vals - self.pair_center) / self.pair_scale
            vals = torch.where((pi[h] > 1e-4).view(1, 1, -1), vals, torch.zeros_like(vals))
            y = y + c[:, h:h + 1] * s[:, h:h + 1] * (vals * pi[h]).sum(-1)
        return y

    def chosen(self):
        return [PAIRS[int(k)] for k in self.pair_probs(1.0).argmax(-1)]


def train(data, cfg: NestedCompConfig, device=None, verbose=False):
    torch.manual_seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = NestedComp(cfg)
    feats = model.features(data).to(device)
    model.to(device)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    z, mask = t(data["z"]), t(data["mask"])
    sy = torch.sqrt(t(np.where(data["mask"], data["y"], 1.0)))
    S = len(data["theta"])
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p is not model.pair_logits]},
                             {"params": [model.pair_logits], "lr": cfg.lr * 4, "weight_decay": 0}],
                            lr=cfg.lr, weight_decay=1e-5)
    steps = cfg.epochs * math.ceil(S / cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [cfg.lr, cfg.lr * 4], total_steps=steps, pct_start=0.05)
    for ep in range(cfg.epochs):
        frac = ep / max(cfg.epochs - 1, 1)
        anneal = min(1.0, max(0.0, (frac - 0.2) / 0.6))
        tau = cfg.tau_end ** anneal
        tot = 0.0
        for idx in torch.randperm(S, device=device).split(cfg.batch):
            y = model(feats[idx], z[idx], tau, hard=frac >= cfg.hard_start)
            mk = mask[idx]
            err = (torch.sqrt(y.clamp_min(1e-4)) - sy[idx]) * mk
            loss = torch.sqrt((err ** 2).sum(1) / mk.sum(1) + 1e-6).mean()
            p = model.pair_probs(tau)
            loss = loss + cfg.lam_entropy * anneal * -(p * torch.log(p + 1e-9)).sum(-1).mean()
            if cfg.units > 1:
                overlap = p @ p.T
                duplicate = overlap[~torch.eye(cfg.units, dtype=torch.bool, device=device)].mean()
                loss = loss + cfg.lam_diversity * anneal * duplicate
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if verbose and ep % max(1, cfg.epochs // 6) == 0:
            print(f"epoch {ep} loss {tot / S:.5f} tau {tau:.2f} {[name(c) for c in model.chosen()]}", flush=True)
    return model


def register_in_extract():
    """Make every composition available to the shared fitter as a named term."""
    from ..main import formula_families as X
    for i, o in PAIRS:
        fi, fo = INNER[i][1], OUTER[o][1]
        X._P[name((i, o))] = lambda z, m, s, fi=fi, fo=fo: s * fo(fi((z - m) / s))
        X.STR[name((i, o))] = o + "(" + i + "((z-m{i})/s{i}))"
