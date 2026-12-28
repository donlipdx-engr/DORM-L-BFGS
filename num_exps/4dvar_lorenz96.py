# =============================================================================
# Stochastic / Mini-Batch 4D-Var Benchmark on Lorenz-96 (L96)
# Google Colab Edition — Zero extra dependencies (stdlib, NumPy, PyTorch)
#
# Benchmarks:
#   1. dorm_lbfgs   (Our method: STORM tracking + RMS H0 + two-sided (eps, M) safeguard)
#   2. mb_lbfgs     (Berahas et al. 2016: Multi-Batch L-BFGS w/ 50% overlap)
#   3. storm        (variance-reduction peer, no quasi-Newton)
#   4. sdlbfgs      (stochastic damped L-BFGS, Powell lower damping)
#   5. adamw        (first-order baseline)
#   6. lbfgs_det    (Liu & Nocedal 1989: full-batch L-BFGS w/ strong-Wolfe ceiling)
# =============================================================================

import csv
import math
import time
from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 0. Experiment Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "n_dim": 500,              # Try 40 first, then scale to 200 or 1000
    "F_forcing": 8.0,
    "dt": 0.05,
    "n_steps": 20,            # assimilation window T = 1.0
    "obs_freq": 2,            # observe every 2 time steps (10 obs times)
    "obs_frac": 0.2,          # observe 20% of state variables per obs time
    "sigma_obs": 0.5,
    "sigma_b": 1.0,
    "steps": 250,
    "batch_size": 500,         # mini-batch size of (t, idx) observations
    "eval_every": 25,
    "use_fp32": False,        # FP64 recommended for 4D-Var adjoint accuracy
    "seed": 42,
    "out_csv": "l96_4dvar_results_n500.csv",
    "opts": ["dorm_lbfgs", "mb_lbfgs", "storm", "sdlbfgs", "adamw", "lbfgs_det"],
    # Per-optimizer step sizes (tuned for stability on unscaled L96 4D-Var)
    "opt_lr": {
        "dorm_lbfgs": 3e-2,   # RMS-preconditioned
        "adamw":      1e-1,   # RMS-preconditioned
        "storm":      5e-4,   # raw gradient -> needs ~100x smaller eta0
        "mb_lbfgs":   2e-3,   # un-clamped H0 -> smaller eta0
        "sdlbfgs":    2e-3,   # un-clamped H0 -> smaller eta0
        "lbfgs_det":  1.0,    # strong-Wolfe line search handles step length
    },
    # DORM L-BFGS & Baseline Safety Hyperparameters
    "k0": 10.0,
    "c_storm": 1e2,
    "beta_min": 0.05,
    "max_h0": 1.0,
    "max_s_norm": 1.5,
    "baseline_max_s_norm": 3.0,  # looser guard for baselines to prevent RK4 blow-up
    "m_mem": 15,
}


# ---------------------------------------------------------------------------
# 1. Reproducibility & Lorenz-96 RK4 Forward Model
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def l96_rhs(x: torch.Tensor, F: float = 8.0) -> torch.Tensor:
    return (torch.roll(x, -1, dims=-1) - torch.roll(x, 2, dims=-1)) * torch.roll(x, 1, dims=-1) - x + F


def l96_rk4_step(x: torch.Tensor, dt: float, F: float = 8.0) -> torch.Tensor:
    k1 = l96_rhs(x, F)
    k2 = l96_rhs(x + 0.5 * dt * k1, F)
    k3 = l96_rhs(x + 0.5 * dt * k2, F)
    k4 = l96_rhs(x + dt * k3, F)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_l96(x0: torch.Tensor, dt: float, n_steps: int, F: float = 8.0) -> torch.Tensor:
    """Returns trajectory of shape (n_steps + 1, n_dim)."""
    traj = [x0]
    x = x0
    for _ in range(n_steps):
        x = l96_rk4_step(x, dt, F)
        traj.append(x)
    return torch.stack(traj, dim=0)


# ---------------------------------------------------------------------------
# 2. Generate Twin Experiment Data (Truth, Background, Observations)
# ---------------------------------------------------------------------------
def make_l96_4dvar_problem(cfg: Dict, device: torch.device):
    set_seed(cfg["seed"])
    n = cfg["n_dim"]
    dtype = torch.get_default_dtype()

    # Spin up onto the L96 attractor
    x_spin = torch.full((n,), cfg["F_forcing"], device=device, dtype=dtype)
    x_spin = x_spin + 0.1 * torch.randn(n, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(1000):
            x_spin = l96_rk4_step(x_spin, cfg["dt"], cfg["F_forcing"])
        x_true = x_spin.clone()
        traj_true = integrate_l96(x_true, cfg["dt"], cfg["n_steps"] * 2, cfg["F_forcing"])

    x_b = x_true + cfg["sigma_b"] * torch.randn(n, device=device, dtype=dtype)

    # Build flat list of (t_idx, var_idx, y_obs)
    obs_t, obs_i, obs_y = [], [], []
    n_obs_per_t = max(1, int(round(n * cfg["obs_frac"])))
    for t_idx in range(cfg["obs_freq"], cfg["n_steps"] + 1, cfg["obs_freq"]):
        chosen = torch.randperm(n, device=device)[:n_obs_per_t]
        y_vals = traj_true[t_idx, chosen] + cfg["sigma_obs"] * torch.randn(n_obs_per_t, device=device, dtype=dtype)
        obs_t.append(torch.full((n_obs_per_t,), t_idx, device=device, dtype=torch.long))
        obs_i.append(chosen)
        obs_y.append(y_vals)

    obs_t = torch.cat(obs_t)
    obs_i = torch.cat(obs_i)
    obs_y = torch.cat(obs_y)
    return {
        "x_true": x_true,
        "x_b": x_b,
        "traj_true": traj_true,
        "obs_t": obs_t,
        "obs_i": obs_i,
        "obs_y": obs_y,
        "N_obs": obs_t.numel(),
    }


def eval_4dvar_cost_and_grad(
    x0: torch.Tensor,
    prob: Dict,
    cfg: Dict,
    obs_idx: torch.Tensor = None,
) -> Tuple[float, torch.Tensor]:
    """Unbiased 4D-Var cost + adjoint gradient on subset obs_idx (or full set if None)."""
    x = x0.detach().clone().requires_grad_(True)
    traj = integrate_l96(x, cfg["dt"], cfg["n_steps"], cfg["F_forcing"])

    # Background term
    j_bg = 0.5 * torch.sum((x - prob["x_b"]) ** 2) / (cfg["sigma_b"] ** 2)

    if obs_idx is None:
        t_sel, i_sel, y_sel = prob["obs_t"], prob["obs_i"], prob["obs_y"]
        scale = 1.0
    else:
        t_sel = prob["obs_t"][obs_idx]
        i_sel = prob["obs_i"][obs_idx]
        y_sel = prob["obs_y"][obs_idx]
        scale = prob["N_obs"] / float(obs_idx.numel())

    pred = traj[t_sel, i_sel]
    j_obs = 0.5 * scale * torch.sum((pred - y_sel) ** 2) / (cfg["sigma_obs"] ** 2)
    loss = j_bg + j_obs
    loss.backward()
    return loss.item(), x.grad.detach().clone()


@torch.no_grad()
def eval_metrics(x0: torch.Tensor, prob: Dict, cfg: Dict) -> Tuple[float, float, float]:
    """Returns (full_cost, analysis_rmse, forecast_rmse_at_2T)."""
    traj = integrate_l96(x0, cfg["dt"], cfg["n_steps"] * 2, cfg["F_forcing"])
    j_bg = 0.5 * torch.sum((x0 - prob["x_b"]) ** 2) / (cfg["sigma_b"] ** 2)
    pred = traj[prob["obs_t"], prob["obs_i"]]
    j_obs = 0.5 * torch.sum((pred - prob["obs_y"]) ** 2) / (cfg["sigma_obs"] ** 2)
    full_cost = (j_bg + j_obs).item()

    n = cfg["n_dim"]
    ana_rmse = (torch.norm(x0 - prob["x_true"]) / math.sqrt(n)).item()
    fcst_rmse = (torch.norm(traj[-1] - prob["traj_true"][-1]) / math.sqrt(n)).item()
    return full_cost, ana_rmse, fcst_rmse


# ---------------------------------------------------------------------------
# 3. Two-Loop L-BFGS Recursion & Safe Step Guard
# ---------------------------------------------------------------------------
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


def safe_step(
    x: torch.Tensor,
    s_k: torch.Tensor,
    max_norm: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """Prevents catastrophic RK4 blow-up from oversized or non-finite steps."""
    sn = torch.norm(s_k)
    if not torch.isfinite(sn) or sn == 0.0:
        return x, torch.zeros_like(x), False
    if sn > max_norm:
        s_k = s_k * (max_norm / (sn + 1e-18))
    return x + s_k, s_k, True


# ---------------------------------------------------------------------------
# 4. Optimizer Runner
# ---------------------------------------------------------------------------
def run_optimizer(opt_name: str, prob: Dict, device: torch.device, cfg: Dict) -> List[Dict]:
    set_seed(cfg["seed"] + 1)
    x = prob["x_b"].clone()
    N_obs = prob["N_obs"]
    bs = min(cfg["batch_size"], N_obs)
    m_mem = cfg["m_mem"]
    eta0 = cfg["opt_lr"][opt_name]
    b_max_s = cfg["baseline_max_s_norm"]
    alpha_rms, delta_rms, eps_curv, M_curv = 0.99, 1e-8, 1e-4, 1e3

    logs = []
    ifo_calls = 0
    lower_triggers, upper_triggers, skipped_pairs = 0, 0, 0
    t_start = time.perf_counter()

    def sample_obs(k_size: int) -> torch.Tensor:
        return torch.randperm(N_obs, device=device)[:k_size]

    if opt_name == "adamw":
        x_param = x.detach().clone().requires_grad_(True)
        opt = torch.optim.AdamW([x_param], lr=eta0, weight_decay=0.0)
    elif opt_name == "lbfgs_det":
        x_param = x.detach().clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [x_param], lr=eta0, max_iter=5, history_size=m_mem, line_search_fn="strong_wolfe"
        )
    elif opt_name == "mb_lbfgs":
        # Berahas et al. (2016) Multi-Batch L-BFGS with 50% overlap
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        overlap_sz = bs // 2
        idx_overlap = sample_obs(overlap_sz)
    elif opt_name in ("dorm_lbfgs", "storm", "sdlbfgs"):
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        idx0 = sample_obs(bs)
        _, g0 = eval_4dvar_cost_and_grad(x, prob, cfg, idx0)
        v_track, v_rms = g0.clone(), g0 * g0
        ifo_calls += bs

    for k in range(cfg["steps"]):
        if opt_name == "adamw":
            idx = sample_obs(bs)
            opt.zero_grad()
            _, g = eval_4dvar_cost_and_grad(x_param.data, prob, cfg, idx)
            x_param.grad = g
            opt.step()
            x = x_param.data.clone()
            ifo_calls += bs

        elif opt_name == "lbfgs_det":
            def closure():
                nonlocal ifo_calls
                opt.zero_grad()
                l_val, g_val = eval_4dvar_cost_and_grad(x_param.data, prob, cfg, None)
                x_param.grad = g_val
                ifo_calls += N_obs
                return torch.tensor(l_val, device=device, dtype=x.dtype)
            opt.step(closure)
            x = x_param.data.clone()

        elif opt_name == "mb_lbfgs":
            # S_k = O_{k-1} (overlap with S_{k-1}) U N_k (fresh 50%)
            idx_cur_new = sample_obs(bs - overlap_sz)
            idx_Sk = torch.cat([idx_overlap, idx_cur_new])

            _, g_Sk = eval_4dvar_cost_and_grad(x, prob, cfg, idx_Sk)
            h0_diag = torch.ones_like(x)
            if len(S_buf) > 0:
                sy = torch.dot(S_buf[-1], Y_buf[-1]).item()
                yy = torch.dot(Y_buf[-1], Y_buf[-1]).item()
                if yy > 1e-18 and sy > 0:
                    gamma = max(1e-6, min(1.0, sy / yy))  # clamped BB scaling
                    h0_diag.fill_(gamma)

            d_k = -lbfgs_two_loop(g_Sk, S_buf, Y_buf, h0_diag)
            eta_k = eta0 / math.sqrt(k + 1.0)
            x_new, s_k, ok = safe_step(x, eta_k * d_k, max_norm=b_max_s)

            if ok:
                # Compute curvature pair on the 50% overlap O_k = idx_cur_new
                _, g_O_old = eval_4dvar_cost_and_grad(x, prob, cfg, idx_cur_new)
                _, g_O_new = eval_4dvar_cost_and_grad(x_new, prob, cfg, idx_cur_new)
                y_k = g_O_new - g_O_old
                if (
                    torch.isfinite(y_k).all()
                    and torch.dot(s_k, y_k).item() > 1e-10 * torch.dot(s_k, s_k).item()
                ):
                    S_buf.append(s_k)
                    Y_buf.append(y_k)
                else:
                    skipped_pairs += 1
                x = x_new
                ifo_calls += bs + 2 * idx_cur_new.numel()
            else:
                skipped_pairs += 1
                ifo_calls += bs

            idx_overlap = idx_cur_new

        elif opt_name == "storm":
            eta_k = eta0 / ((k + cfg["k0"]) ** (1.0 / 3.0))
            beta_k = max(cfg["beta_min"], min(1.0, cfg["c_storm"] * eta_k * eta_k))
            x_new, s_k, ok = safe_step(x, -eta_k * v_track, max_norm=b_max_s)
            idx = sample_obs(bs)
            if ok:
                _, g_minus = eval_4dvar_cost_and_grad(x, prob, cfg, idx)
                _, g_plus = eval_4dvar_cost_and_grad(x_new, prob, cfg, idx)
                if torch.isfinite(g_minus).all() and torch.isfinite(g_plus).all():
                    v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)
                    x = x_new
                else:
                    skipped_pairs += 1
                ifo_calls += 2 * bs
            else:
                skipped_pairs += 1

        elif opt_name == "sdlbfgs":
            eta_k = eta0 / math.sqrt(k + 1.0)
            h0_diag = torch.ones_like(v_track)
            if len(S_buf) > 0:
                sy = torch.dot(S_buf[-1], Y_buf[-1]).item()
                yy = torch.dot(Y_buf[-1], Y_buf[-1]).item()
                if yy > 1e-18 and sy > 0:
                    gamma = max(1e-6, min(1.0, sy / yy))  # clamped BB scaling
                    h0_diag.fill_(gamma)

            d_k = -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)
            x_new, s_k, ok = safe_step(x, eta_k * d_k, max_norm=b_max_s)
            if ok:
                idx = sample_obs(bs)
                _, g_minus = eval_4dvar_cost_and_grad(x, prob, cfg, idx)
                _, g_plus = eval_4dvar_cost_and_grad(x_new, prob, cfg, idx)
                if torch.isfinite(g_minus).all() and torch.isfinite(g_plus).all():
                    y_hat = g_plus - g_minus
                    q_k = torch.dot(s_k, y_hat).item()
                    sBs = torch.dot(s_k, s_k / (h0_diag + 1e-12)).item()
                    if q_k < 0.2 * sBs:
                        theta = (0.8 * sBs) / (sBs - q_k + 1e-18)
                        y_k = theta * y_hat + (1.0 - theta) * (s_k / (h0_diag + 1e-12))
                    else:
                        y_k = y_hat
                    S_buf.append(s_k)
                    Y_buf.append(y_k)
                    v_track = g_plus
                    x = x_new
                else:
                    skipped_pairs += 1
                ifo_calls += 2 * bs
            else:
                skipped_pairs += 1

        elif opt_name == "dorm_lbfgs":
            eta_k = eta0 / ((k + cfg["k0"]) ** (1.0 / 3.0))
            beta_k = max(cfg["beta_min"], min(1.0, cfg["c_storm"] * eta_k * eta_k))

            v_rms = alpha_rms * v_rms + (1.0 - alpha_rms) * (v_track * v_track)
            v_rms_hat = v_rms / (1.0 - alpha_rms ** (k + 1))
            h0_diag = torch.clamp(1.0 / (torch.sqrt(v_rms_hat) + delta_rms), max=cfg["max_h0"])
            d_k = -h0_diag * v_track if (k == 0 or len(S_buf) == 0) else -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)

            s_k = eta_k * d_k
            s_norm = torch.norm(s_k)
            if s_norm > cfg["max_s_norm"]:
                s_k = s_k * (cfg["max_s_norm"] / (s_norm + 1e-18))
            x_new = x + s_k
            s_norm2 = torch.dot(s_k, s_k).item()

            idx = sample_obs(bs)
            _, g_minus = eval_4dvar_cost_and_grad(x, prob, cfg, idx)
            _, g_plus = eval_4dvar_cost_and_grad(x_new, prob, cfg, idx)
            v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)

            if s_norm2 > 1e-14 and torch.isfinite(g_plus).all() and torch.isfinite(g_minus).all():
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
                S_buf.append(s_k)
                Y_buf.append(y_k)

            x = x_new
            ifo_calls += 2 * bs

        if k % cfg["eval_every"] == 0 or k == cfg["steps"] - 1:
            elapsed = time.perf_counter() - t_start
            full_cost, ana_rmse, fcst_rmse = eval_metrics(x, prob, cfg)
            row = {
                "optimizer": opt_name, "n_dim": cfg["n_dim"], "step": k,
                "ifo_calls": ifo_calls, "elapsed_sec": round(elapsed, 4),
                "full_cost": full_cost, "analysis_rmse": ana_rmse, "forecast_rmse": fcst_rmse,
                "lower_triggers": lower_triggers, "upper_triggers": upper_triggers,
                "skipped_pairs": skipped_pairs,
            }
            logs.append(row)
            print(
                f"[{opt_name:10s} | n={cfg['n_dim']:4d}] step {k:3d} | IFO {ifo_calls:6d} | "
                f"J={full_cost:8.3f} | anaRMSE={ana_rmse:.4f} | fcstRMSE={fcst_rmse:.4f} | "
                f"skip={skipped_pairs} | t={elapsed:5.2f}s"
            )
    return logs


def main(cfg: Dict = CONFIG):
    torch.set_default_dtype(torch.float32 if cfg["use_fp32"] else torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | dtype: {torch.get_default_dtype()}")
    prob = make_l96_4dvar_problem(cfg, device)
    print(f"Lorenz-96 4D-Var problem: n={cfg['n_dim']}, N_obs={prob['N_obs']}")

    all_logs = []
    for opt_name in cfg["opts"]:
        all_logs.extend(run_optimizer(opt_name, prob, device, cfg))

    with open(cfg["out_csv"], "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_logs[0].keys()))
        writer.writeheader()
        writer.writerows(all_logs)
    print(f"Saved {len(all_logs)} rows to {cfg['out_csv']}")

    from google.colab import files
    files.download(cfg["out_csv"])

main(CONFIG)