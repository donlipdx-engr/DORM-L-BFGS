# =============================================================================
# 3D Time-Dependent Gross-Pitaevskii Equation (GPE) PINN Benchmark
# Google Colab Edition — Zero extra dependencies (stdlib, NumPy, PyTorch)
#
#   i * psi_t = (-1/2 * Laplacian + V(r) + g * |psi|^2) * psi
#   Domain: r = (x, y, z) in [-4, 4]^3, t in [0, 1.0], g = 1.0
#   V(r) = 0.5 * (x^2 + y^2 + z^2)   (3D harmonic trap)
#   IC:  psi_0(r) = pi^(-3/4) * exp(-0.5 * |r|^2)
#
# Locked scalable DORM L-BFGS recipe from 1D KS (1e4 -> 1e6):
#   eta0=1e-3, k0=10.0, max_h0=1.0, max_s_norm=0.05, beta_min=0.05, m_mem=15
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
# 0. Experiment Configuration (Start at n = 1e3; scale to 1e4, 1e5, 1e6)
# ---------------------------------------------------------------------------
CONFIG = {
    "sizes": [1_000],  # scale up: [1_000, 10_000, 100_000, 1_000_000]
    "opts": ["dorm_lbfgs", "storm", "sdlbfgs", "adamw", "adamw_lbfgs", "soap"],
    "steps": 500,
    "batch_size": 512,
    "eval_every": 50,
    "use_fp32": False,     # FP64 recommended for clean 2nd-order derivatives
    "seed": 42,
    "out_csv": "gpe3d_benchmark_results_1e3.csv",
    # Locked DORM L-BFGS hyperparameters
    "eta0": 1e-3,
    "k0": 10.0,
    "c_storm": 1e4,
    "beta_min": 0.05,
    "max_h0": 1.0,
    "max_s_norm": 0.05,
    # 3D GPE Physics & Reference Grid
    "L_box": 4.0,          # spatial domain [-L_box, L_box]^3
    "T_final": 1.0,
    "g_nonlin": 1.0,       # repulsive cubic interaction
    "lambda_ic": 10.0,
    "Nx_ref": 32,          # 32^3 spectral grid for TSFP reference
    "nt_ref": 200,         # time steps for Strang splitting
    "save_t_frames": 5,    # saved time slices for L2 evaluation
}


# ---------------------------------------------------------------------------
# 1. Reproducibility & Utilities
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def flatten_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters() if p.requires_grad])


def assign_params(model: nn.Module, flat: torch.Tensor):
    offset = 0
    for p in model.parameters():
        if p.requires_grad:
            numel = p.numel()
            p.data.copy_(flat[offset : offset + numel].view_as(p))
            offset += numel


def flatten_grads(model: nn.Module) -> torch.Tensor:
    grads = []
    for p in model.parameters():
        if p.requires_grad:
            grads.append(
                torch.zeros_like(p).view(-1) if p.grad is None else p.grad.data.view(-1)
            )
    return torch.cat(grads)


# ---------------------------------------------------------------------------
# 2. 3D Time-Splitting Fourier Pseudospectral (TSFP) Reference Solver
# ---------------------------------------------------------------------------
def solve_gpe3d_tsfp(
    L_box: float = 4.0,
    Nx: int = 32,
    T_final: float = 1.0,
    nt: int = 200,
    g_nonlin: float = 1.0,
    save_frames: int = 5,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Second-order Strang splitting for 3D time-dependent GPE."""
    x = np.linspace(-L_box, L_box, Nx, endpoint=False)
    dx = 2.0 * L_box / Nx
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r2 = X**2 + Y**2 + Z**2
    V = 0.5 * r2

    # Normalized 3D Gaussian IC
    psi0 = (np.pi ** -0.75) * np.exp(-0.5 * r2)
    psi = torch.tensor(psi0, dtype=torch.complex128, device=device)
    V_t = torch.tensor(V, dtype=torch.float64, device=device)

    k1d = np.fft.fftfreq(Nx, d=dx) * (2.0 * np.pi)
    KX, KY, KZ = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2
    dt = T_final / nt
    kinetic_phase = torch.exp(
        -1j * 0.5 * dt * torch.tensor(k2, dtype=torch.float64, device=device)
    )

    save_every = max(1, nt // (save_frames - 1))
    coords_list, t_list, u_list, v_list = [], [], [], []

    # Subsample spatial grid slightly (stride=2 -> 16^3 = 4096 pts/frame) for fast eval
    sl = slice(None, None, 2)
    xs = torch.tensor(X[sl, sl, sl].reshape(-1, 1), dtype=torch.get_default_dtype(), device=device)
    ys = torch.tensor(Y[sl, sl, sl].reshape(-1, 1), dtype=torch.get_default_dtype(), device=device)
    zs = torch.tensor(Z[sl, sl, sl].reshape(-1, 1), dtype=torch.get_default_dtype(), device=device)
    xyz_eval = torch.cat([xs, ys, zs], dim=1)

    def record(t_val: float, psi_cur: torch.Tensor):
        sub = psi_cur[sl, sl, sl].reshape(-1, 1)
        coords_list.append(xyz_eval)
        t_list.append(torch.full((xyz_eval.shape[0], 1), t_val, dtype=xs.dtype, device=device))
        u_list.append(sub.real.to(xs.dtype))
        v_list.append(sub.imag.to(xs.dtype))

    record(0.0, psi)
    for step in range(1, nt + 1):
        # Half-step potential + nonlinear
        pot = V_t + g_nonlin * (psi.real**2 + psi.imag**2)
        psi = psi * torch.exp(-0.5j * dt * pot)
        # Full-step kinetic in Fourier space
        psi_k = torch.fft.fftn(psi)
        psi = torch.fft.ifftn(psi_k * kinetic_phase)
        # Half-step potential + nonlinear
        pot = V_t + g_nonlin * (psi.real**2 + psi.imag**2)
        psi = psi * torch.exp(-0.5j * dt * pot)

        if step % save_every == 0 or step == nt:
            record(step * dt, psi)

    return (
        torch.cat(coords_list, dim=0),
        torch.cat(t_list, dim=0),
        torch.cat(u_list, dim=0),
        torch.cat(v_list, dim=0),
    )


# ---------------------------------------------------------------------------
# 3. 3D+t Complex PINN MLP scaled to target parameter count n
# ---------------------------------------------------------------------------
def build_gpe3d_pinn(target_params: int, L_box: float = 4.0, T_final: float = 1.0):
    in_dim = 4   # (x, y, z, t) normalized to [-1, 1]
    out_dim = 2  # (u, v) = (Re(psi), Im(psi))
    depth = 4

    a = depth - 1
    b = in_dim + out_dim + depth
    c = -target_params
    width = max(8, int(round((-b + math.sqrt(max(0.0, b * b - 4 * a * c))) / (2 * a))))

    class GPE3DPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.L_box = L_box
            self.T_final = T_final
            layers = [nn.Linear(in_dim, width), nn.Tanh()]
            for _ in range(depth - 1):
                layers.extend([nn.Linear(width, width), nn.Tanh()])
            layers.append(nn.Linear(width, out_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, xyz: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            x_norm = xyz / self.L_box
            t_norm = 2.0 * (t / self.T_final) - 1.0
            return self.net(torch.cat([x_norm, t_norm], dim=-1))

    return GPE3DPINN(), width, depth


# ---------------------------------------------------------------------------
# 4. 3D GPE Loss & Evaluation Metrics
# ---------------------------------------------------------------------------
def gpe3d_loss(
    model: nn.Module,
    xyz_col: torch.Tensor,
    t_col: torch.Tensor,
    xyz_ic: torch.Tensor,
    g_nonlin: float = 1.0,
    lambda_ic: float = 10.0,
) -> torch.Tensor:
    xyz = xyz_col.clone().requires_grad_(True)
    t = t_col.clone().requires_grad_(True)

    uv = model(xyz, t)
    u = uv[:, 0:1]
    v = uv[:, 1:2]
    ones = torch.ones_like(u)

    # First derivatives
    du_xyz = torch.autograd.grad(u, xyz, ones, create_graph=True)[0]
    dv_xyz = torch.autograd.grad(v, xyz, ones, create_graph=True)[0]
    u_t = torch.autograd.grad(u, t, ones, create_graph=True)[0]
    v_t = torch.autograd.grad(v, t, ones, create_graph=True)[0]

    # 3D Laplacians: u_xx + u_yy + u_zz and v_xx + v_yy + v_zz
    lap_u = sum(
        torch.autograd.grad(du_xyz[:, d : d + 1], xyz, ones, create_graph=True)[0][:, d : d + 1]
        for d in range(3)
    )
    lap_v = sum(
        torch.autograd.grad(dv_xyz[:, d : d + 1], xyz, ones, create_graph=True)[0][:, d : d + 1]
        for d in range(3)
    )

    r2 = torch.sum(xyz**2, dim=1, keepdim=True)
    V = 0.5 * r2
    rho = u**2 + v**2
    eff_pot = V + g_nonlin * rho

    # Real & Imaginary residuals of i*psi_t = (-0.5*lap + V + g*|psi|^2)*psi
    f_r = u_t + 0.5 * lap_v - eff_pot * v
    f_i = v_t - 0.5 * lap_u + eff_pot * u
    loss_pde = torch.mean(f_r**2 + f_i**2)

    # Initial condition loss at t = 0
    t_zero = torch.zeros(xyz_ic.shape[0], 1, device=xyz_ic.device, dtype=xyz_ic.dtype)
    uv_ic = model(xyz_ic, t_zero)
    r2_ic = torch.sum(xyz_ic**2, dim=1, keepdim=True)
    u0_exact = (math.pi ** -0.75) * torch.exp(-0.5 * r2_ic)
    loss_ic = torch.mean((uv_ic[:, 0:1] - u0_exact) ** 2 + uv_ic[:, 1:2] ** 2)

    return loss_pde + lambda_ic * loss_ic


@torch.no_grad()
def eval_gpe3d_metrics(
    model: nn.Module,
    ref_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    chunk_size: int = 8192,
) -> Tuple[float, float]:
    xyz_g, t_g, u_ref, v_ref = ref_data
    preds = [model(xyz_g[i : i + chunk_size], t_g[i : i + chunk_size]) for i in range(0, xyz_g.shape[0], chunk_size)]
    uv = torch.cat(preds, dim=0)
    u_p, v_p = uv[:, 0:1], uv[:, 1:2]

    err_num = torch.sqrt(torch.sum((u_p - u_ref) ** 2 + (v_p - v_ref) ** 2))
    err_den = torch.sqrt(torch.sum(u_ref**2 + v_ref**2))
    rel_l2 = (err_num / err_den).item()

    # Relative density error: || |psi_p|^2 - |psi_ref|^2 || / || |psi_ref|^2 ||
    rho_p = u_p**2 + v_p**2
    rho_r = u_ref**2 + v_ref**2
    rho_l2 = (torch.norm(rho_p - rho_r) / torch.norm(rho_r)).item()
    return rel_l2, rho_l2


# ---------------------------------------------------------------------------
# 5. Two-Loop L-BFGS & Lightweight SOAP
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


class SimpleSOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.95, 0.999), eps=1e-8, weight_decay=0.0, precond_freq=10, max_precond_dim=1024):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, precond_freq=precond_freq, max_precond_dim=max_precond_dim))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd, freq, max_dim = group["lr"], group["betas"], group["eps"], group["weight_decay"], group["precond_freq"], group["max_precond_dim"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    p.mul_(1.0 - lr * wd)
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["use_soap"] = (p.ndim == 2 and p.shape[0] <= max_dim and p.shape[1] <= max_dim)
                    if state["use_soap"]:
                        m, n = p.shape
                        state["L"] = torch.eye(m, dtype=p.dtype, device=p.device) * eps
                        state["R"] = torch.eye(n, dtype=p.dtype, device=p.device) * eps
                        state["QL"] = torch.eye(m, dtype=p.dtype, device=p.device)
                        state["QR"] = torch.eye(n, dtype=p.dtype, device=p.device)
                state["step"] += 1
                t = state["step"]
                if not state["use_soap"]:
                    m, v = state["m"], state["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    p.addcdiv_(m / (1.0 - b1**t), (v / (1.0 - b2**t)).sqrt().add_(eps), value=-lr)
                else:
                    L, R = state["L"], state["R"]
                    L.mul_(b2).addmm_(g, g.t(), alpha=1.0 - b2)
                    R.mul_(b2).addmm_(g.t(), g, alpha=1.0 - b2)
                    if t == 1 or t % freq == 0:
                        _, state["QL"] = torch.linalg.eigh(L)
                        _, state["QR"] = torch.linalg.eigh(R)
                    QL, QR = state["QL"], state["QR"]
                    g_rot = QL.t() @ g @ QR
                    m, v = state["m"], state["v"]
                    m.mul_(b1).add_(g_rot, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                    upd_rot = (m / (1.0 - b1**t)) / ((v / (1.0 - b2**t)).sqrt() + eps)
                    p.add_(QL @ upd_rot @ QR.t(), alpha=-lr)


# ---------------------------------------------------------------------------
# 6. Training Loop Runner
# ---------------------------------------------------------------------------
def sample_batch(batch_size: int, L_box: float, T_final: float, device: torch.device, dtype: torch.dtype):
    xyz_col = (torch.rand(batch_size, 3, device=device, dtype=dtype) * 2.0 - 1.0) * L_box
    t_col = torch.rand(batch_size, 1, device=device, dtype=dtype) * T_final
    xyz_ic = (torch.rand(batch_size // 2, 3, device=device, dtype=dtype) * 2.0 - 1.0) * L_box
    return xyz_col, t_col, xyz_ic


def run_optimizer(opt_name: str, target_params: int, ref_data, device: torch.device, cfg: Dict) -> List[Dict]:
    set_seed(cfg["seed"])
    dtype = torch.get_default_dtype()
    model, width, depth = build_gpe3d_pinn(target_params, cfg["L_box"], cfg["T_final"])
    model.to(device)
    actual_params = count_params(model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    logs, ifo_calls = [], 0
    t_start = time.perf_counter()
    m_mem, alpha_rms, delta_rms, eps_curv, M_curv = 15, 0.99, 1e-8, 1e-4, 1e3
    beta_k_log = 0.0
    lower_triggers, upper_triggers = 0, 0
    bs, L_box, T_final, g_nl, lam_ic = cfg["batch_size"], cfg["L_box"], cfg["T_final"], cfg["g_nonlin"], cfg["lambda_ic"]

    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    elif opt_name == "soap":
        opt = SimpleSOAP(model.parameters(), lr=1e-3, precond_freq=10)
    elif opt_name == "adamw_lbfgs":
        switch_step = int(0.5 * cfg["steps"])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        fixed_batch = sample_batch(min(bs * 4, 2048), L_box, T_final, device, dtype)
        switched = False
    elif opt_name in ("dorm_lbfgs", "storm", "sdlbfgs"):
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        xc0, tc0, xic0 = sample_batch(bs, L_box, T_final, device, dtype)
        model.zero_grad()
        gpe3d_loss(model, xc0, tc0, xic0, g_nl, lam_ic).backward()
        g0 = flatten_grads(model)
        v_track, v_rms = g0.clone(), g0 * g0
        ifo_calls += bs

    for k in range(cfg["steps"]):
        if opt_name in ("adamw", "soap"):
            xc, tc, xic = sample_batch(bs, L_box, T_final, device, dtype)
            opt.zero_grad()
            loss = gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic)
            loss.backward()
            opt.step()
            ifo_calls += bs
            cur_loss = loss.item()

        elif opt_name == "adamw_lbfgs":
            if k < switch_step:
                xc, tc, xic = sample_batch(bs, L_box, T_final, device, dtype)
                opt.zero_grad()
                loss = gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic)
                loss.backward()
                opt.step()
                ifo_calls += bs
                cur_loss = loss.item()
            else:
                if not switched:
                    opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=5, history_size=m_mem, line_search_fn="strong_wolfe")
                    switched = True
                xf, tf, xif = fixed_batch
                def closure():
                    nonlocal ifo_calls
                    opt.zero_grad()
                    l = gpe3d_loss(model, xf, tf, xif, g_nl, lam_ic)
                    l.backward()
                    ifo_calls += xf.shape[0]
                    return l
                cur_loss = opt.step(closure).item()

        elif opt_name == "storm":
            eta_k = cfg["eta0"] / ((k + cfg["k0"]) ** (1.0 / 3.0))
            beta_k = max(cfg["beta_min"], min(1.0, cfg["c_storm"] * eta_k * eta_k))
            beta_k_log = beta_k
            x_old = flatten_params(model)
            x_new = x_old - eta_k * v_track
            xc, tc, xic = sample_batch(bs, L_box, T_final, device, dtype)
            model.zero_grad()
            gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic).backward()
            g_minus = flatten_grads(model)
            assign_params(model, x_new)
            model.zero_grad()
            loss = gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic)
            loss.backward()
            g_plus = flatten_grads(model)
            v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)
            ifo_calls += 2 * bs
            cur_loss = loss.item()

        elif opt_name == "sdlbfgs":
            eta_k = cfg["eta0"] / math.sqrt(k + 1.0)
            x_old = flatten_params(model)
            h0_diag = torch.ones_like(v_track)
            if len(S_buf) > 0:
                sy, yy = torch.dot(S_buf[-1], Y_buf[-1]).item(), torch.dot(Y_buf[-1], Y_buf[-1]).item()
                if yy > 1e-18 and sy > 0:
                    h0_diag.fill_(sy / yy)
            d_k = -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)
            x_new = x_old + eta_k * d_k
            s_k = x_new - x_old
            xc, tc, xic = sample_batch(bs, L_box, T_final, device, dtype)
            model.zero_grad()
            gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic).backward()
            g_minus = flatten_grads(model)
            assign_params(model, x_new)
            model.zero_grad()
            loss = gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic)
            loss.backward()
            g_plus = flatten_grads(model)
            y_hat = g_plus - g_minus
            q_k = torch.dot(s_k, y_hat).item()
            sBs = torch.dot(s_k, s_k / (h0_diag + 1e-12)).item()
            if q_k < 0.2 * sBs:
                theta = (0.8 * sBs) / (sBs - q_k + 1e-18)
                y_k = theta * y_hat + (1.0 - theta) * (s_k / (h0_diag + 1e-12))
            else:
                y_k = y_hat
            S_buf.append(s_k); Y_buf.append(y_k)
            v_track = g_plus
            ifo_calls += 2 * bs
            cur_loss = loss.item()

        elif opt_name == "dorm_lbfgs":
            eta_k = cfg["eta0"] / ((k + cfg["k0"]) ** (1.0 / 3.0))
            beta_k = max(cfg["beta_min"], min(1.0, cfg["c_storm"] * eta_k * eta_k))
            beta_k_log = beta_k

            v_rms = alpha_rms * v_rms + (1.0 - alpha_rms) * (v_track * v_track)
            v_rms_hat = v_rms / (1.0 - alpha_rms ** (k + 1))
            h0_diag = torch.clamp(1.0 / (torch.sqrt(v_rms_hat) + delta_rms), max=cfg["max_h0"])

            d_k = -h0_diag * v_track if (k == 0 or len(S_buf) == 0) else -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)

            x_old = flatten_params(model)
            s_k = eta_k * d_k
            s_norm = torch.norm(s_k)
            if s_norm > cfg["max_s_norm"]:
                s_k = s_k * (cfg["max_s_norm"] / (s_norm + 1e-18))
            x_new = x_old + s_k
            s_norm2 = torch.dot(s_k, s_k).item()

            xc, tc, xic = sample_batch(bs, L_box, T_final, device, dtype)
            model.zero_grad()
            gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic).backward()
            g_minus = flatten_grads(model)

            assign_params(model, x_new)
            model.zero_grad()
            loss = gpe3d_loss(model, xc, tc, xic, g_nl, lam_ic)
            loss.backward()
            g_plus = flatten_grads(model)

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
                S_buf.append(s_k); Y_buf.append(y_k)

            ifo_calls += 2 * bs
            cur_loss = loss.item()

        if k % cfg["eval_every"] == 0 or k == cfg["steps"] - 1:
            elapsed = time.perf_counter() - t_start
            rel_l2, rho_l2 = eval_gpe3d_metrics(model, ref_data)
            peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            row = {
                "optimizer": opt_name, "target_params": target_params, "actual_params": actual_params,
                "width": width, "depth": depth, "step": k, "ifo_calls": ifo_calls,
                "elapsed_sec": round(elapsed, 4), "loss": cur_loss,
                "rel_l2": rel_l2, "rho_l2": rho_l2, "beta_k": round(beta_k_log, 6),
                "peak_mem_mb": round(peak_mem_mb, 2),
                "lower_triggers": lower_triggers, "upper_triggers": upper_triggers,
            }
            logs.append(row)
            print(
                f"[{opt_name:11s} | n={actual_params:>9d}] step {k:4d} | "
                f"IFO {ifo_calls:7d} | loss {cur_loss:.3e} | L2 {rel_l2:.3e} | "
                f"rhoL2 {rho_l2:.3e} | t={elapsed:5.1f}s | mem={peak_mem_mb:6.1f}MB"
            )
    return logs


def main(cfg: Dict = CONFIG):
    torch.set_default_dtype(torch.float32 if cfg["use_fp32"] else torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | dtype: {torch.get_default_dtype()}")
    print("Generating 3D TSFP reference solution for GPE...")
    ref_data = solve_gpe3d_tsfp(
        L_box=cfg["L_box"], Nx=cfg["Nx_ref"], T_final=cfg["T_final"],
        nt=cfg["nt_ref"], g_nonlin=cfg["g_nonlin"], save_frames=cfg["save_t_frames"],
        device=device,
    )
    all_logs = []
    for n in cfg["sizes"]:
        for opt_name in cfg["opts"]:
            try:
                all_logs.extend(run_optimizer(opt_name, n, ref_data, device, cfg))
            except RuntimeError as e:
                print(f"Skipping {opt_name} at n={n}: {e}")
    if all_logs:
        with open(cfg["out_csv"], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_logs[0].keys()))
            writer.writeheader()
            writer.writerows(all_logs)
        print(f"Saved {len(all_logs)} rows to {cfg['out_csv']}")

    from google.colab import files
    files.download(cfg["out_csv"])

main(CONFIG)