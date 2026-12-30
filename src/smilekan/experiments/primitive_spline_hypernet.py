"""PrimitiveSplineHypernet: fixed primitive equations with per-slice parameters from a hypernetwork.

    code_i = Encoder(smile_i) in R^d                 (amortised per-slice code)
    (c_i, m_i, s_i) = Head(code_i)                    (edge coefficients and internal params)
    y(z) = c_i0 + sum_t c_it psi_t((z - m_it)/s_it; z) + spline_i(z)

psi_t are wing-linear (or bounded) finance primitives, so wings grow at most linearly.
`z_times_tanh` is a product node. The spline is a natural cubic (linear tails) residual edge;
whatever it has to explain is reported as "unexplained". A group lasso on each edge's
contribution switches primitives off across all slices at once. Durrleman's g and Lee's
bound are penalised on a collocation grid reaching into the wings.
"""
import math
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as tF

# name -> (function of (z, u=(z-m)/s, s), has internal params)
PRIMITIVES = {
    "lin": (lambda z, u, s: z, False),
    "hyp": (lambda z, u, s: s * torch.sqrt(u * u + 1), True),
    "tanh": (lambda z, u, s: torch.tanh(u), True),
    "softplus": (lambda z, u, s: s * tF.softplus(u), True),
    "gauss": (lambda z, u, s: torch.exp(-u * u), True),
    "z_tanh": (lambda z, u, s: z * torch.tanh(u), True),
    "logq": (lambda z, u, s: torch.log1p(u * u), True),
    "atan": (lambda z, u, s: torch.atan(u), True),
}


@dataclass
class Config:
    terms: tuple = tuple(PRIMITIVES)
    code_dim: int = 6
    hidden: int = 96
    spline_knots: int = 8        # 0 removes the spline edge
    lam_arb: float = 1.0         # butterfly + Lee penalty weight (after warm-up)
    lam_group: float = 2e-3      # group lasso on edge contributions
    lam_spline: float = 1e-2
    lr: float = 4e-3
    epochs: int = 300
    batch: int = 256
    warmup: float = 0.25
    seed: int = 0


def natural_spline_basis(z, knots):
    """Natural cubic spline basis without constant/linear part: linear tails by construction."""
    K = knots.numel()
    last = knots[-1]
    def d(j):
        return (tF.relu(z - knots[j]) ** 3 - tF.relu(z - last) ** 3) / (last - knots[j])
    ref = d(K - 2)
    return torch.stack([d(j) - ref for j in range(K - 2)], -1) / (last - knots[0]) ** 2


class PrimitiveSplineHypernet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.terms = list(cfg.terms)
        self.nonlin = [t for t in self.terms if PRIMITIVES[t][1]]
        self.register_buffer("grid", torch.linspace(-3.5, 2.5, 25))
        self.register_buffer("knots", torch.linspace(-4, 3, max(cfg.spline_knots, 3)))
        h = cfg.hidden
        self.encoder = nn.Sequential(nn.Linear(2 * len(self.grid) + 1, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                     nn.Linear(h, cfg.code_dim))
        n_spl = cfg.spline_knots - 2 if cfg.spline_knots else 0
        self.n_out = 1 + len(self.terms) + 2 * len(self.nonlin) + n_spl
        self.head = nn.Sequential(nn.Linear(cfg.code_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                  nn.Linear(h, self.n_out))
        with torch.no_grad():
            self.head[-1].weight *= 0.1
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = 1.0

    # ---- encoder input: the smile resampled on a fixed grid, plus where it was observed ----
    def features(self, z, y, mask, theta):
        out = np.zeros((len(theta), 2 * len(self.grid) + 1), np.float32)
        g = self.grid.cpu().numpy()
        for i in range(len(theta)):
            zi, yi = z[i][mask[i]], y[i][mask[i]]
            o = np.argsort(zi)
            zi, yi = zi[o], yi[o]
            out[i, :len(g)] = np.sqrt(np.interp(g, zi, yi)) - 1
            out[i, len(g):-1] = (g >= zi[0]) & (g <= zi[-1])
        out[:, -1] = np.log(theta) / 5
        return torch.from_numpy(out)

    def params_from(self, feats):
        return self.head(self.encoder(feats))

    def contributions(self, raw, z):
        """(B,N,T) contribution of every primitive edge, plus the spline edge (B,N)."""
        T, M = len(self.terms), len(self.nonlin)
        c = raw[:, 1:1 + T]
        m = 3 * torch.tanh(raw[:, 1 + T:1 + T + M] / 3)
        s = tF.softplus(raw[:, 1 + T + M:1 + T + 2 * M] + 0.5) + 0.1
        cols = []
        for t, name in enumerate(self.terms):
            fn, has = PRIMITIVES[name]
            if has:
                j = self.nonlin.index(name)
                u, sj = (z - m[:, j:j + 1]) / s[:, j:j + 1], s[:, j:j + 1]
            else:
                u, sj = z, 1.0
            cols.append(c[:, t:t + 1] * fn(z, u, sj))
        contrib = torch.stack(cols, -1)
        if self.cfg.spline_knots:
            coef = raw[:, 1 + T + 2 * M:]
            spline = (natural_spline_basis(z, self.knots) * coef[:, None, :]).sum(-1)
        else:
            spline = torch.zeros_like(z)
        return contrib, spline

    def forward(self, raw, z):
        contrib, spline = self.contributions(raw, z)
        return raw[:, :1] + contrib.sum(-1) + spline


def arbitrage_penalty(model, raw, theta, n=48):
    """Mean squared violation of Durrleman (g >= 0), Lee (slope <= 2) and positivity."""
    B = raw.shape[0]
    # collocation: stratified-random points reaching well past the data into the wings
    u = (torch.arange(n, device=raw.device) + torch.rand(B, n, device=raw.device)) / n
    z = (torch.sinh(3 * (2 * u - 1)) / math.sinh(3) * 12).requires_grad_(True)
    y = model(raw, z)
    dy, = torch.autograd.grad(y.sum(), z, create_graph=True)
    d2y, = torch.autograd.grad(dy.sum(), z, create_graph=True)
    yc = y.clamp_min(0.05)
    g = (1 - z * dy / (2 * yc)) ** 2 - dy ** 2 / 4 * (1 / yc + theta[:, None] / 4) + d2y / 2
    lee = dy.abs() * theta[:, None].sqrt()
    return (tF.relu(1e-3 - g).clamp_max(10) ** 2).mean() + (tF.relu(lee - 2) ** 2).mean() + (tF.relu(0.05 - y) ** 2).mean()


def train(data, cfg: Config, device=None, verbose=False):
    """data: dict with z, y, mask (S,N), theta (S,). Returns (model, history)."""
    torch.manual_seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = PrimitiveSplineHypernet(cfg)
    feats = model.features(data["z"], data["y"], data["mask"], data["theta"]).to(device)
    model.to(device)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    z, mask, theta = t(data["z"]), t(data["mask"]), t(data["theta"])
    sy = torch.sqrt(t(np.where(data["mask"], data["y"], 1.0)))
    S = len(theta)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    steps = cfg.epochs * max(1, math.ceil(S / cfg.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=0.05, final_div_factor=100)
    hist = []
    for ep in range(cfg.epochs):
        frac = ep / cfg.epochs
        ramp = min(1.0, max(0.0, (frac - cfg.warmup) / cfg.warmup))
        tot = fit_tot = 0.0
        for idx in torch.randperm(S, device=device).split(cfg.batch):
            raw = model.params_from(feats[idx])
            contrib, spline = model.contributions(raw, z[idx])
            y = raw[:, :1] + contrib.sum(-1) + spline
            mk, n = mask[idx], mask[idx].sum(1, keepdim=True)
            err = (torch.sqrt(y.clamp_min(1e-4)) - sy[idx]) * mk
            fit_loss = (err ** 2 / n).sum(1).mean()
            # Huber-like on the rmse scale so a few bad slices do not dominate
            data_loss = torch.sqrt((err ** 2 / n).sum(1) + 1e-6).mean()
            # group lasso: each edge's rms contribution (mean removed) over the whole batch
            cm = (contrib * mk[..., None]).sum(1, keepdim=True) / n[..., None]
            group = torch.sqrt(((contrib - cm) ** 2 * mk[..., None]).sum((0, 1)) / mk.sum() + 1e-8).sum()
            spl = torch.sqrt((spline ** 2 * mk).sum() / mk.sum() + 1e-8)
            loss = data_loss + cfg.lam_group * ramp * group + cfg.lam_spline * ramp * spl
            if cfg.lam_arb and ramp > 0:
                loss = loss + cfg.lam_arb * ramp * arbitrage_penalty(model, raw, theta[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            fit_tot += fit_loss.item() * len(idx)
        hist.append((tot / S, math.sqrt(fit_tot / S)))
        if verbose and (ep % max(1, cfg.epochs // 10) == 0 or ep == cfg.epochs - 1):
            print(f"epoch {ep:4d} loss {hist[-1][0]:.5f} rmse {hist[-1][1]:.5f}", flush=True)
    return model, hist


@torch.no_grad()
def edge_importance(model, data):
    """RMS (mean-removed) contribution of each edge over the data: the KAN's primitive ranking."""
    dev = next(model.parameters()).device
    raw = model.params_from(model.features(data["z"], data["y"], data["mask"], data["theta"]).to(dev))
    z = torch.as_tensor(data["z"], dtype=torch.float32, device=dev)
    mk = torch.as_tensor(data["mask"], dtype=torch.float32, device=dev)
    contrib, spline = model.contributions(raw, z)
    cols = torch.cat([contrib, spline[..., None]], -1)
    mean = (cols * mk[..., None]).sum(1, keepdim=True) / mk.sum(1)[:, None, None]
    rms = torch.sqrt(((cols - mean) ** 2 * mk[..., None]).sum((0, 1)) / mk.sum())
    return dict(zip(model.terms + ["spline"], rms.cpu().tolist()))


def config_dict(cfg):
    return asdict(cfg)
