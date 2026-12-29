# =============================================================================
# 2D Allen-Cahn PINN Benchmark + Stochasticity (Batch-Size / SNR) Stress Test
#
# PDE: u_t - eps^2 * (u_xx + u_yy) + 5 * (u^3 - u) = 0  on [-1,1]^2 x [0,1]
# IC:  u(x, y, 0) = 0.5 * sin(pi * x) * sin(pi * y)  +  periodic BCs
#
# Optimizers (6):
#   1. dorm_lbfgs      (ours: STORM tracking + RMS H0 + two-sided (eps, M) safeguard)
#   2. mb_lbfgs        (Berahas et al. 2016: 50% overlap)
#   3. slbfgs_moritz   (Moritz et al. 2016: SVRG anchor + periodic L-BFGS)
#   4. storm           (Cutkosky & Orabona 2019)
#   5. adamw           (standard first-order PINN baseline)
#   6. lbfgs_det       (full-batch deterministic L-BFGS + Strong Wolfe ceiling)
# =============================================================================

import csv
import math
import time
from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 0. Experiment Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "eps_ac": 0.05,                  # interface width parameter
    "n_colloc_pool": 4096,           # fixed collocation pool (so lbfgs_det sees exact finite sum)
    "n_ic": 512,
    "n_bc": 512,
    "n_eval": 2048,
    "steps": 1500,                    # stochastic steps (bump to 1500+ for final paper curves)
    "lbfgs_det_steps": 100,          # full-batch Strong Wolfe iterations (ceiling)
    "eval_every": 100,
    "bs_list": [64, 256, 1024],      # stochasticity stress test: high noise -> low noise
    "out_csv": "allen_cahn_2d_stochasticity_benchmark.csv",
    "opts": [
        "dorm_lbfgs",
        "mb_lbfgs",
        "slbfgs_moritz",
        "storm",
        "adamw",
        "lbfgs_det",
    ],
    "opt_lr": {
        "dorm_lbfgs":    1e-3,
        "mb_lbfgs":      5e-3,
        "slbfgs_moritz": 5e-3,
        "storm":         5e-3,
        "adamw":         1e-3,
    },
    # DORM L-BFGS & SQN hyperparameters
    "k0": 10.0,
    "c_storm": 1e2,
    "beta_min": 0.05,
    "max_h0": 1.0,
    "max_s_norm": 0.25,
    "baseline_max_s_norm": 2.0,
    "m_mem": 15,
    "eps_curv": 1.0,
    "M_curv": 1e3,
    # SLBFGS (Moritz et al.)
    "slbfgs_update_freq": 10,
    "slbfgs_anchor_bs": 512,
    # Loss weights
    "w_ic": 10.0,
    "w_bc": 5.0,
}

# ---------------------------------------------------------------------------
# 1. Reproducibility & Flat Parameter Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat: torch.Tensor):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[offset:offset + n].view_as(p))
        offset += n


def get_flat_grad(model: nn.Module) -> torch.Tensor:
    return torch.cat([
        (p.grad if p.grad is not None else torch.zeros_like(p)).contiguous().view(-1)
        for p in model.parameters()
    ])


def lbfgs_two_loop(v: torch.Tensor, S: deque, Y: deque, h0_diag: torch.Tensor) -> torch.Tensor:
    q = v.clone()
    m = len(S)
    if m == 0:
        return h0_diag * q
    s_list, y_list = list(S), list(Y)
    rhos = [1.0 / (torch.dot(s_list[i], y_list[i]).item() + 1e-18) for i in range(m)]
    alphas = [0.0] * m
    for i in range(m - 1, -1, -1):
        a = rhos[i] * torch.dot(s_list[i], q).item()
        alphas[i] = a
        q.add_(y_list[i], alpha=-a)
    r = h0_diag * q
    for i in range(m):
        beta = rhos[i] * torch.dot(y_list[i], r).item()
        r.add_(s_list[i], alpha=alphas[i] - beta)
    return r


def safe_step(x: torch.Tensor, s_k: torch.Tensor, max_norm: float) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    sn = torch.norm(s_k)
    if not torch.isfinite(sn) or sn == 0.0:
        return x, torch.zeros_like(x), False
    if sn > max_norm:
        s_k = s_k * (max_norm / (sn + 1e-18))
    return x + s_k, s_k, True


# ---------------------------------------------------------------------------
# 2. Smooth PINN MLP & 2D Allen-Cahn Data / Loss
# ---------------------------------------------------------------------------
class AllenCahnPINN(nn.Module):
    def __init__(self, width: int = 64, depth: int = 4):
        super().__init__()
        layers = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        return self.net(xyt)


def build_points(cfg: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(cfg["seed"])

    def rand_u(n, lo=-1.0, hi=1.0):
        return (lo + (hi - lo) * torch.rand(n, 1, generator=g)).to(device)

    # Interior collocation pool (x, y, t)
    x_c, y_c, t_c = rand_u(cfg["n_colloc_pool"]), rand_u(cfg["n_colloc_pool"]), rand_u(cfg["n_colloc_pool"], 0.0, 1.0)
    xyt_pool = torch.cat([x_c, y_c, t_c], dim=1)

    # Evaluation interior points
    x_e, y_e, t_e = rand_u(cfg["n_eval"]), rand_u(cfg["n_eval"]), rand_u(cfg["n_eval"], 0.0, 1.0)
    xyt_eval = torch.cat([x_e, y_e, t_e], dim=1)

    # Initial condition points: t = 0
    x_ic, y_ic = rand_u(cfg["n_ic"]), rand_u(cfg["n_ic"])
    t_ic = torch.zeros_like(x_ic)
    xyt_ic = torch.cat([x_ic, y_ic, t_ic], dim=1)
    u_ic = 0.5 * torch.sin(math.pi * x_ic) * torch.sin(math.pi * y_ic)

    # Periodic boundary condition pairs: x = -1/+1 and y = -1/+1
    nb = cfg["n_bc"] // 2
    yb, tb = rand_u(nb), rand_u(nb, 0.0, 1.0)
    bc_xm = torch.cat([-torch.ones_like(yb), yb, tb], dim=1)
    bc_xp = torch.cat([ torch.ones_like(yb), yb, tb], dim=1)
    xb, tb2 = rand_u(nb), rand_u(nb, 0.0, 1.0)
    bc_ym = torch.cat([xb, -torch.ones_like(xb), tb2], dim=1)
    bc_yp = torch.cat([xb,  torch.ones_like(xb), tb2], dim=1)

    return {
        "xyt_pool": xyt_pool, "xyt_eval": xyt_eval,
        "xyt_ic": xyt_ic, "u_ic": u_ic,
        "bc_xm": bc_xm, "bc_xp": bc_xp, "bc_ym": bc_ym, "bc_yp": bc_yp,
    }


def pde_residual_loss(model: nn.Module, xyt: torch.Tensor, eps_ac: float) -> torch.Tensor:
    pts = xyt.detach().requires_grad_(True)
    u = model(pts)
    grads = torch.autograd.grad(u, pts, torch.ones_like(u), create_graph=True)[0]
    u_x, u_y, u_t = grads[:, 0:1], grads[:, 1:2], grads[:, 2:3]
    u_xx = torch.autograd.grad(u_x, pts, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    u_yy = torch.autograd.grad(u_y, pts, torch.ones_like(u_y), create_graph=True)[0][:, 1:2]
    res = u_t - (eps_ac ** 2) * (u_xx + u_yy) + 5.0 * (u ** 3 - u)
    return torch.mean(res ** 2)


def total_loss(model: nn.Module, xyt_c: torch.Tensor, pts_dict: Dict[str, torch.Tensor], cfg: Dict) -> torch.Tensor:
    l_pde = pde_residual_loss(model, xyt_c, cfg["eps_ac"])
    l_ic = torch.mean((model(pts_dict["xyt_ic"]) - pts_dict["u_ic"]) ** 2)
    l_bc = (
        torch.mean((model(pts_dict["bc_xm"]) - model(pts_dict["bc_xp"])) ** 2)
        + torch.mean((model(pts_dict["bc_ym"]) - model(pts_dict["bc_yp"])) ** 2)
    )
    return l_pde + cfg["w_ic"] * l_ic + cfg["w_bc"] * l_bc


def measure_gradient_snr(model: nn.Module, pts_dict: Dict[str, torch.Tensor], bs: int,
                         cfg: Dict, n_trials: int = 8) -> float:
    """Empirical gradient SNR = ||mean(g)||^2 / mean(||g - mean(g)||^2) across random mini-batches."""
    pool = pts_dict["xyt_pool"]
    n_pool = pool.size(0)
    grads = []
    for _ in range(n_trials):
        idx = np.random.choice(n_pool, size=bs, replace=False)
        model.zero_grad(set_to_none=True)
        loss = total_loss(model, pool[idx], pts_dict, cfg)
        loss.backward()
        grads.append(get_flat_grad(model).detach())
    G = torch.stack(grads)
    g_mean = G.mean(dim=0)
    sig2 = torch.dot(g_mean, g_mean).item()
    var = torch.mean(torch.sum((G - g_mean) ** 2, dim=1)).item()
    return sig2 / (var + 1e-18)


# ---------------------------------------------------------------------------
# 3. Single Optimizer Runner
# ---------------------------------------------------------------------------
def run_optimizer(opt_name: str, bs: int, pts_dict: Dict[str, torch.Tensor],
                  device: torch.device, cfg: Dict) -> List[Dict]:
    set_seed(cfg["seed"] + 1)
    model = AllenCahnPINN(width=64, depth=4).to(device)
    pool = pts_dict["xyt_pool"]
    n_pool = pool.size(0)
    m_mem = cfg["m_mem"]
    alpha_rms, delta_rms = 0.99, 1e-8
    eps_curv, M_curv = cfg["eps_curv"], cfg["M_curv"]

    logs = []
    ifo_points = 0
    lower_triggers, upper_triggers, skipped_pairs = 0, 0, 0
    t_start = time.perf_counter()

    def rand_idx(k_sz: int) -> np.ndarray:
        return np.random.choice(n_pool, size=k_sz, replace=False)

    def grad_on_indices(flat_w: torch.Tensor, idxs: np.ndarray) -> Tuple[float, torch.Tensor]:
        set_flat_params(model, flat_w)
        model.zero_grad(set_to_none=True)
        loss = total_loss(model, pool[idxs], pts_dict, cfg)
        loss.backward()
        return loss.item(), get_flat_grad(model).detach()

    # Log initial gradient SNR for this batch size
    init_snr = measure_gradient_snr(model, pts_dict, bs, cfg, n_trials=8) if opt_name != "lbfgs_det" else float("inf")

    if opt_name == "lbfgs_det":
        opt = torch.optim.LBFGS(
            model.parameters(), lr=1.0, max_iter=20,
            history_size=m_mem, line_search_fn="strong_wolfe"
        )
        for k in range(cfg["lbfgs_det_steps"]):
            eval_calls = [0]
            def closure():
                opt.zero_grad(set_to_none=True)
                loss = total_loss(model, pool, pts_dict, cfg)
                loss.backward()
                eval_calls[0] += 1
                return loss
            loss_val = opt.step(closure).item()
            ifo_points += eval_calls[0] * n_pool
            if k % 20 == 0 or k == cfg["lbfgs_det_steps"] - 1:
                eval_loss = total_loss(model, pts_dict["xyt_eval"], pts_dict, cfg).item()
                elapsed = time.perf_counter() - t_start
                logs.append({
                    "optimizer": opt_name, "batch_size": n_pool, "init_snr": round(init_snr, 4),
                    "step": k, "ifo_points": ifo_points, "elapsed_sec": round(elapsed, 3),
                    "train_loss": round(loss_val, 6), "eval_loss": round(eval_loss, 6),
                    "lower_triggers": 0, "upper_triggers": 0, "skipped_pairs": 0,
                })
                print(
                    f"[{opt_name:13s}|bs={n_pool:4d}] step {k:3d} | IFO {ifo_points:8d} | "
                    f"trainL={loss_val:.5f} | evalL={eval_loss:.5f} | t={elapsed:5.1f}s"
                )
        return logs

    eta0 = cfg["opt_lr"][opt_name]
    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=eta0, weight_decay=0.0)
    elif opt_name == "mb_lbfgs":
        x = get_flat_params(model)
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        overlap_sz = bs // 2
        idx_overlap = rand_idx(overlap_sz)
    elif opt_name == "slbfgs_moritz":
        x = get_flat_params(model)
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        w_snap, g_snap = x.clone(), None
        w_bar, w_bar_prev = torch.zeros_like(x), None
        L_freq = cfg["slbfgs_update_freq"]
    elif opt_name in ("dorm_lbfgs", "storm"):
        x = get_flat_params(model)
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        _, g0 = grad_on_indices(x, rand_idx(bs))
        v_track, v_rms = g0.clone(), g0 * g0
        ifo_points += bs

    train_loss_val = float("nan")
    for k in range(cfg["steps"]):
        if opt_name == "adamw":
            idx = rand_idx(bs)
            opt.zero_grad(set_to_none=True)
            loss = total_loss(model, pool[idx], pts_dict, cfg)
            loss.backward()
            opt.step()
            train_loss_val = loss.item()
            ifo_points += bs

        elif opt_name == "mb_lbfgs":
            idx_cur_new = rand_idx(bs - overlap_sz)
            idx_Sk = np.concatenate([idx_overlap, idx_cur_new])
            train_loss_val, g_Sk = grad_on_indices(x, idx_Sk)
            h0_diag = torch.ones_like(x)
            if len(S_buf) > 0:
                sy = torch.dot(S_buf[-1], Y_buf[-1]).item()
                yy = torch.dot(Y_buf[-1], Y_buf[-1]).item()
                if yy > 1e-18 and sy > 0:
                    h0_diag.fill_(max(1e-6, min(1.0, sy / yy)))
            d_k = -lbfgs_two_loop(g_Sk, S_buf, Y_buf, h0_diag)
            eta_k = eta0 / math.sqrt(k + 1.0)
            x_new, s_k, ok = safe_step(x, eta_k * d_k, max_norm=cfg["baseline_max_s_norm"])
            if ok:
                _, g_O_old = grad_on_indices(x, idx_cur_new)
                _, g_O_new = grad_on_indices(x_new, idx_cur_new)
                y_k = g_O_new - g_O_old
                if torch.isfinite(y_k).all() and torch.dot(s_k, y_k).item() > 1e-10 * torch.dot(s_k, s_k).item():
                    S_buf.append(s_k); Y_buf.append(y_k)
                else:
                    skipped_pairs += 1
                x = x_new
                set_flat_params(model, x)
                ifo_points += bs + 2 * len(idx_cur_new)
            else:
                skipped_pairs += 1
                ifo_points += bs
            idx_overlap = idx_cur_new

        elif opt_name == "slbfgs_moritz":
            if k % (2 * L_freq) == 0:
                w_snap = x.clone()
                anchor_bs = min(n_pool, cfg["slbfgs_anchor_bs"])
                _, g_snap = grad_on_indices(w_snap, rand_idx(anchor_bs))
                ifo_points += anchor_bs
            idx = rand_idx(bs)
            train_loss_val, g_cur = grad_on_indices(x, idx)
            _, g_ref = grad_on_indices(w_snap, idx)
            v_svrg = g_cur - g_ref + g_snap
            ifo_points += 2 * bs
            h0_diag = torch.ones_like(x)
            if len(S_buf) > 0:
                sy = torch.dot(S_buf[-1], Y_buf[-1]).item()
                yy = torch.dot(Y_buf[-1], Y_buf[-1]).item()
                if yy > 1e-18 and sy > 0:
                    h0_diag.fill_(max(1e-6, min(1.0, sy / yy)))
            d_k = -lbfgs_two_loop(v_svrg, S_buf, Y_buf, h0_diag)
            eta_k = eta0 / math.sqrt(k + 1.0)
            x, _, ok = safe_step(x, eta_k * d_k, max_norm=cfg["baseline_max_s_norm"])
            if not ok:
                skipped_pairs += 1
            set_flat_params(model, x)
            w_bar.add_(x)
            if (k + 1) % L_freq == 0:
                w_avg = w_bar / L_freq
                w_bar.zero_()
                if w_bar_prev is not None:
                    idx_h = rand_idx(bs)
                    _, g_prev = grad_on_indices(w_bar_prev, idx_h)
                    _, g_avg = grad_on_indices(w_avg, idx_h)
                    s_k = w_avg - w_bar_prev
                    y_k = g_avg - g_prev
                    if torch.isfinite(y_k).all() and torch.dot(s_k, y_k).item() > 1e-10 * torch.dot(s_k, s_k).item():
                        S_buf.append(s_k); Y_buf.append(y_k)
                    else:
                        skipped_pairs += 1
                    ifo_points += 2 * bs
                w_bar_prev = w_avg.clone()
                set_flat_params(model, x)

        elif opt_name == "storm":
            eta_k = eta0 / ((k + cfg["k0"]) ** (1.0 / 3.0))
            beta_k = max(cfg["beta_min"], min(1.0, cfg["c_storm"] * eta_k * eta_k))
            x_new, _, ok = safe_step(x, -eta_k * v_track, max_norm=cfg["baseline_max_s_norm"])
            idx = rand_idx(bs)
            if ok:
                _, g_minus = grad_on_indices(x, idx)
                train_loss_val, g_plus = grad_on_indices(x_new, idx)
                if torch.isfinite(g_minus).all() and torch.isfinite(g_plus).all():
                    v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)
                    x = x_new
                else:
                    skipped_pairs += 1
                ifo_points += 2 * bs
            else:
                skipped_pairs += 1
            set_flat_params(model, x)

        elif opt_name == "dorm_lbfgs":
            eta_k = eta0 / ((k + cfg["k0"]) ** (1.0 / 3.0))
            beta_k = max(cfg["beta_min"], min(1.0, cfg["c_storm"] * eta_k * eta_k))

            v_rms = alpha_rms * v_rms + (1.0 - alpha_rms) * (v_track * v_track)
            v_rms_hat = v_rms / (1.0 - alpha_rms ** (k + 1))
            h0_diag = torch.clamp(1.0 / (torch.sqrt(v_rms_hat) + delta_rms), max=cfg["max_h0"])
            d_k = -h0_diag * v_track if (k == 0 or len(S_buf) == 0) else -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)

            x_new, s_k, ok = safe_step(x, eta_k * d_k, max_norm=cfg["max_s_norm"])
            s_norm2 = torch.dot(s_k, s_k).item()

            idx = rand_idx(bs)
            _, g_minus = grad_on_indices(x, idx)
            train_loss_val, g_plus = grad_on_indices(x_new, idx)
            v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)

            if ok and s_norm2 > 1e-14 and torch.isfinite(g_plus).all() and torch.isfinite(g_minus).all():
                y_hat = g_plus - g_minus
                q_k = torch.dot(s_k, y_hat).item()
                y_norm2 = torch.dot(y_hat, y_hat).item()
                rho_k = q_k / s_norm2
                sigma_k = y_norm2 / q_k if q_k > 0 else float("inf")
                if rho_k >= eps_curv and sigma_k <= M_curv:
                    y_k = y_hat
                elif rho_k < eps_curv:
                    lower_triggers += 1
                    theta_k = max(0.0, min(1.0, (1.0 - eps_curv) * s_norm2 / max(s_norm2 - q_k, 1e-18)))
                    y_k = theta_k * y_hat + (1.0 - theta_k) * (eps_curv * s_k)
                else:
                    upper_triggers += 1
                    y_k = ((M_curv * q_k) / (y_norm2 + 1e-18)) * y_hat
                    if torch.dot(s_k, y_k).item() < eps_curv * s_norm2:
                        y_k = eps_curv * s_k
                S_buf.append(s_k); Y_buf.append(y_k)

            x = x_new
            set_flat_params(model, x)
            ifo_points += 2 * bs

        if k % cfg["eval_every"] == 0 or k == cfg["steps"] - 1:
            eval_loss = total_loss(model, pts_dict["xyt_eval"], pts_dict, cfg).item()
            elapsed = time.perf_counter() - t_start
            logs.append({
                "optimizer": opt_name, "batch_size": bs, "init_snr": round(init_snr, 4),
                "step": k, "ifo_points": ifo_points, "elapsed_sec": round(elapsed, 3),
                "train_loss": round(train_loss_val, 6), "eval_loss": round(eval_loss, 6),
                "lower_triggers": lower_triggers, "upper_triggers": upper_triggers,
                "skipped_pairs": skipped_pairs,
            })
            print(
                f"[{opt_name:13s}|bs={bs:4d}] step {k:3d} | IFO {ifo_points:8d} | "
                f"trainL={train_loss_val:.5f} | evalL={eval_loss:.5f} | "
                f"L={lower_triggers:3d} U={upper_triggers:3d} skip={skipped_pairs:3d} | t={elapsed:5.1f}s"
            )
    return logs


def main(cfg: Dict = CONFIG):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | 2D Allen-Cahn PINN + Batch-Size/SNR Stress Test")
    pts_dict = build_points(cfg, device)

    all_logs = []
    # Run full-batch deterministic L-BFGS ceiling once
    if "lbfgs_det" in cfg["opts"]:
        all_logs.extend(run_optimizer("lbfgs_det", cfg["n_colloc_pool"], pts_dict, device, cfg))

    # Run stochasticity stress test across batch sizes
    stoch_opts = [o for o in cfg["opts"] if o != "lbfgs_det"]
    for bs in cfg["bs_list"]:
        print(f"\n=== Batch Size = {bs} ===")
        for opt_name in stoch_opts:
            all_logs.extend(run_optimizer(opt_name, bs, pts_dict, device, cfg))

    with open(cfg["out_csv"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_logs[0].keys()))
        writer.writeheader()
        writer.writerows(all_logs)
    print(f"\nSaved {len(all_logs)} rows to {cfg['out_csv']}")

main(CONFIG)
