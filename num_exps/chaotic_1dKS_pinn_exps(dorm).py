# =============================================================================
# Kuramoto-Sivashinsky (KS) 1D Chaotic PINN Benchmark — Google Colab Edition
# Zero extra dependencies: uses only pre-installed Python stdlib, NumPy, PyTorch
#
# High-dimensional stable DORM L-BFGS:
#   - Clamped RMS base matrix H_0^{(k)} (max_h0 = 10.0, enforcing Lemma 1 bound)
#   - Scale-invariant trust-region cap (max_s_norm = 0.5, independent of n)
#   - Safe curvature-pair insertion (skips degenerate or exploded y_hat)
#   - eta0 = 1e-3, c_storm = 1e4 (smooth STORM tracking)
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
# 0. Experiment Configuration (Edit here — safe for Colab cells)
# ---------------------------------------------------------------------------
CONFIG = {
    "sizes": [1e3],  # scale up to [1e4, 1e5, 1e6, 1e7]
    "opts": ["dorm_lbfgs", "storm", "sdlbfgs", "adamw", "adamw_lbfgs", "soap"],
    "steps": 500,          # iterations per (size, optimizer) run
    "batch_size": 512,     # collocation batch size b
    "eval_every": 50,      # logging & relative L2 eval interval
    "use_fp32": False,     # False = FP64 (recommended for u_xxxx stability)
    "seed": 42,
    "out_csv": "ks_benchmark_results_scalable.csv",
    # Hyperparameters for DORM L-BFGS & STORM
    "eta0": 1e-3,          # stable step size matched to AdamW
    "k0": 10.0,
    "c_storm": 1e4,        # gives beta_0 ~ 0.002 at eta0 = 1e-3
    "max_h0": 1.0,        # explicit upper spectral bound on H_0^{(k)} (Lemma 1)
    "max_s_norm": 0.05,     # scale-invariant trust-region step cap (independent of n)
    # PDE & reference domain
    "L": 32.0 * np.pi,
    "Nx": 128,
    "T_final": 50.0,
    "dt": 0.05,
    "save_every": 10,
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
            if p.grad is None:
                grads.append(torch.zeros_like(p).view(-1))
            else:
                grads.append(p.grad.data.view(-1))
    return torch.cat(grads)


# ---------------------------------------------------------------------------
# 2. ETDRK4 Spectral Reference Solver for 1D KS Equation
#    u_t + u u_x + u_xx + u_xxxx = 0, x in [0, 32*pi], t in [0, T_final]
# ---------------------------------------------------------------------------
def solve_ks_etdrk4(
    L: float = 32.0 * np.pi,
    Nx: int = 128,
    T_final: float = 50.0,
    dt: float = 0.05,
    save_every: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(0, L, Nx, endpoint=False)
    u0 = np.cos(x / 16.0) * (1.0 + np.sin(x / 16.0))
    v = np.fft.fft(u0)

    k = (2.0 * np.pi / L) * np.fft.fftfreq(Nx, d=1.0 / Nx)
    lin = k**2 - k**4

    M_quad = 32
    r = np.exp(1j * np.pi * (np.arange(1, M_quad + 1) - 0.5) / M_quad)
    LR = dt * lin[:, None] + r[None, :]

    E = np.exp(dt * lin)
    E2 = np.exp(dt * lin / 2.0)
    Q = dt * np.real(np.mean((np.exp(LR / 2.0) - 1.0) / LR, axis=1))
    f1 = dt * np.real(
        np.mean((-4.0 - LR + np.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / LR**3, axis=1)
    )
    f2 = dt * np.real(
        np.mean((2.0 + LR + np.exp(LR) * (-2.0 + LR)) / LR**3, axis=1)
    )
    f3 = dt * np.real(
        np.mean((-4.0 - 3.0 * LR - LR**2 + np.exp(LR) * (4.0 - LR)) / LR**3, axis=1)
    )
    g = -0.5j * k

    nsteps = int(round(T_final / dt))
    uu = [u0.copy()]
    tt = [0.0]

    for n in range(1, nsteps + 1):
        Nv = g * np.fft.fft(np.real(np.fft.ifft(v)) ** 2)
        a = E2 * v + Q * Nv
        Na = g * np.fft.fft(np.real(np.fft.ifft(a)) ** 2)
        b = E2 * v + Q * Na
        Nb = g * np.fft.fft(np.real(np.fft.ifft(b)) ** 2)
        c = E2 * a + Q * (2.0 * Nb - Nv)
        Nc = g * np.fft.fft(np.real(np.fft.ifft(c)) ** 2)
        v = E * v + Nv * f1 + 2.0 * (Na + Nb) * f2 + Nc * f3
        if n % save_every == 0:
            uu.append(np.real(np.fft.ifft(v)))
            tt.append(n * dt)

    return x, np.array(tt), np.array(uu)


# ---------------------------------------------------------------------------
# 3. Periodic Fourier-Feature MLP scaled to target parameter count n
# ---------------------------------------------------------------------------
def build_ks_pinn(target_params: int, n_harmonics: int = 8, L: float = 32.0 * np.pi):
    in_dim = 2 * n_harmonics + 1
    out_dim = 1
    depth = 4

    a = depth - 1
    b = in_dim + out_dim + depth
    c = -target_params
    disc = b * b - 4 * a * c
    width = max(8, int(round((-b + math.sqrt(max(0.0, disc))) / (2 * a))))

    class KSPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.L = L
            self.register_buffer(
                "freqs",
                torch.arange(1, n_harmonics + 1, dtype=torch.get_default_dtype())
                * (2.0 * math.pi / L),
            )
            layers = [nn.Linear(in_dim, width), nn.Tanh()]
            for _ in range(depth - 1):
                layers.extend([nn.Linear(width, width), nn.Tanh()])
            layers.append(nn.Linear(width, out_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor, t: torch.Tensor, T_final: float = 50.0):
            angles = x * self.freqs[None, :]
            t_norm = 2.0 * (t / T_final) - 1.0
            feats = torch.cat([torch.cos(angles), torch.sin(angles), t_norm], dim=-1)
            return self.net(feats)

    model = KSPINN()
    return model, width, depth


# ---------------------------------------------------------------------------
# 4. KS PDE Loss & Relative L2 Error
# ---------------------------------------------------------------------------
def ks_loss(
    model: nn.Module,
    x_col: torch.Tensor,
    t_col: torch.Tensor,
    x_ic: torch.Tensor,
    u_ic: torch.Tensor,
    lambda_ic: float = 10.0,
    T_final: float = 50.0,
) -> torch.Tensor:
    x_c = x_col.clone().requires_grad_(True)
    t_c = t_col.clone().requires_grad_(True)

    u = model(x_c, t_c, T_final=T_final)
    ones = torch.ones_like(u)

    u_t = torch.autograd.grad(u, t_c, ones, create_graph=True)[0]
    u_x = torch.autograd.grad(u, x_c, ones, create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_c, ones, create_graph=True)[0]
    u_xxx = torch.autograd.grad(u_xx, x_c, ones, create_graph=True)[0]
    u_xxxx = torch.autograd.grad(u_xxx, x_c, ones, create_graph=True)[0]

    residual = u_t + u * u_x + u_xx + u_xxxx
    loss_pde = torch.mean(residual**2)

    t_zero = torch.zeros_like(x_ic)
    u_pred_ic = model(x_ic, t_zero, T_final=T_final)
    loss_ic = torch.mean((u_pred_ic - u_ic) ** 2)

    return loss_pde + lambda_ic * loss_ic


@torch.no_grad()
def eval_rel_l2(
    model: nn.Module,
    x_grid: torch.Tensor,
    t_grid: torch.Tensor,
    u_ref: torch.Tensor,
    T_final: float = 50.0,
    chunk_size: int = 8192,
) -> float:
    preds = []
    N = x_grid.shape[0]
    for i in range(0, N, chunk_size):
        preds.append(model(x_grid[i : i + chunk_size], t_grid[i : i + chunk_size], T_final))
    u_pred = torch.cat(preds, dim=0)
    return (torch.norm(u_pred - u_ref) / torch.norm(u_ref)).item()


# ---------------------------------------------------------------------------
# 5. Two-Loop L-BFGS Recursion Utility
# ---------------------------------------------------------------------------
def lbfgs_two_loop(
    v: torch.Tensor,
    S: deque,
    Y: deque,
    h0_diag: torch.Tensor,
) -> torch.Tensor:
    q = v.clone()
    m = len(S)
    if m == 0:
        return h0_diag * q

    s_list = list(S)
    y_list = list(Y)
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


# ---------------------------------------------------------------------------
# 6. Lightweight SOAP Optimizer (Kronecker Eigenbasis AdamW)
# ---------------------------------------------------------------------------
class SimpleSOAP(torch.optim.Optimizer):
    """Self-contained SOAP implementation for 2D Linear weights + AdamW fallback."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.95, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        precond_freq: int = 10,
        max_precond_dim: int = 1024,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precond_freq=precond_freq,
            max_precond_dim=max_precond_dim,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            freq = group["precond_freq"]
            max_dim = group["max_precond_dim"]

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
                    state["use_soap"] = (
                        p.ndim == 2 and p.shape[0] <= max_dim and p.shape[1] <= max_dim
                    )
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
                    m_hat = m / (1.0 - b1**t)
                    v_hat = v / (1.0 - b2**t)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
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
                    m_hat = m / (1.0 - b1**t)
                    v_hat = v / (1.0 - b2**t)
                    upd_rot = m_hat / (v_hat.sqrt() + eps)
                    p.add_(QL @ upd_rot @ QR.t(), alpha=-lr)


# ---------------------------------------------------------------------------
# 7. Training Loop Runner for All 6 Optimizers
# ---------------------------------------------------------------------------
def sample_batch(
    batch_size: int,
    L: float,
    T_final: float,
    device: torch.device,
    dtype: torch.dtype,
):
    x_col = torch.rand(batch_size, 1, device=device, dtype=dtype) * L
    t_col = torch.rand(batch_size, 1, device=device, dtype=dtype) * T_final
    x_ic = torch.rand(batch_size // 4, 1, device=device, dtype=dtype) * L
    u_ic = torch.cos(x_ic / 16.0) * (1.0 + torch.sin(x_ic / 16.0))
    return x_col, t_col, x_ic, u_ic


def run_optimizer(
    opt_name: str,
    target_params: int,
    steps: int,
    batch_size: int,
    ref_data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    eta0: float = 1e-3,
    k0: float = 10.0,
    c_storm: float = 1e4,
    max_h0: float = 10.0,
    max_s_norm: float = 0.5,
    L: float = 32.0 * np.pi,
    T_final: float = 50.0,
    eval_every: int = 50,
    seed: int = 42,
) -> List[Dict]:
    set_seed(seed)
    dtype = torch.get_default_dtype()
    model, width, depth = build_ks_pinn(target_params, L=L)
    model.to(device)
    actual_params = count_params(model)
    x_grid, t_grid, u_ref = ref_data

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    logs = []
    ifo_calls = 0
    t_start = time.perf_counter()

    m_mem = 15
    alpha_rms = 0.99
    delta_rms = 1e-8
    eps_curv = 1e-4
    M_curv = 1e3
    beta_k_log = 0.0

    if opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    elif opt_name == "soap":
        opt = SimpleSOAP(model.parameters(), lr=1e-3, precond_freq=10)
    elif opt_name == "adamw_lbfgs":
        switch_step = int(0.5 * steps)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
        fixed_batch = sample_batch(min(batch_size * 4, 4096), L, T_final, device, dtype)
        switched = False
    elif opt_name in ("dorm_lbfgs", "storm", "sdlbfgs"):
        S_buf, Y_buf = deque(maxlen=m_mem), deque(maxlen=m_mem)
        x_c0, t_c0, x_i0, u_i0 = sample_batch(batch_size, L, T_final, device, dtype)
        model.zero_grad()
        loss0 = ks_loss(model, x_c0, t_c0, x_i0, u_i0, T_final=T_final)
        loss0.backward()
        g0 = flatten_grads(model)
        v_track = g0.clone()
        v_rms = g0 * g0
        ifo_calls += batch_size
        lower_triggers = 0
        upper_triggers = 0

    for k in range(steps):
        if opt_name in ("adamw", "soap"):
            x_c, t_c, x_i, u_i = sample_batch(batch_size, L, T_final, device, dtype)
            opt.zero_grad()
            loss = ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final)
            loss.backward()
            opt.step()
            ifo_calls += batch_size
            cur_loss = loss.item()

        elif opt_name == "adamw_lbfgs":
            if k < switch_step:
                x_c, t_c, x_i, u_i = sample_batch(batch_size, L, T_final, device, dtype)
                opt.zero_grad()
                loss = ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final)
                loss.backward()
                opt.step()
                ifo_calls += batch_size
                cur_loss = loss.item()
            else:
                if not switched:
                    opt = torch.optim.LBFGS(
                        model.parameters(),
                        lr=1.0,
                        max_iter=5,
                        history_size=m_mem,
                        line_search_fn="strong_wolfe",
                    )
                    switched = True
                xf, tf, xif, uif = fixed_batch

                def closure():
                    nonlocal ifo_calls
                    opt.zero_grad()
                    l = ks_loss(model, xf, tf, xif, uif, T_final=T_final)
                    l.backward()
                    ifo_calls += xf.shape[0]
                    return l

                cur_loss = opt.step(closure).item()

        elif opt_name == "storm":
            eta_k = eta0 / ((k + k0) ** (1.0 / 3.0))
            beta_k = min(1.0, c_storm * eta_k * eta_k)
            beta_k_log = beta_k

            x_old = flatten_params(model)
            x_new = x_old - eta_k * v_track

            x_c, t_c, x_i, u_i = sample_batch(batch_size, L, T_final, device, dtype)
            model.zero_grad()
            ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final).backward()
            g_minus = flatten_grads(model)

            assign_params(model, x_new)
            model.zero_grad()
            loss = ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final)
            loss.backward()
            g_plus = flatten_grads(model)

            v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)
            ifo_calls += 2 * batch_size
            cur_loss = loss.item()

        elif opt_name == "sdlbfgs":
            eta_k = eta0 / math.sqrt(k + 1.0)
            x_old = flatten_params(model)

            h0_diag = torch.ones_like(v_track)
            if len(S_buf) > 0:
                sy = torch.dot(S_buf[-1], Y_buf[-1]).item()
                yy = torch.dot(Y_buf[-1], Y_buf[-1]).item()
                if yy > 1e-18 and sy > 0:
                    h0_diag.fill_(sy / yy)

            d_k = -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)
            x_new = x_old + eta_k * d_k
            s_k = x_new - x_old

            x_c, t_c, x_i, u_i = sample_batch(batch_size, L, T_final, device, dtype)
            model.zero_grad()
            ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final).backward()
            g_minus = flatten_grads(model)

            assign_params(model, x_new)
            model.zero_grad()
            loss = ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final)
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

            S_buf.append(s_k)
            Y_buf.append(y_k)
            v_track = g_plus
            ifo_calls += 2 * batch_size
            cur_loss = loss.item()

        elif opt_name == "dorm_lbfgs":
            eta_k = eta0 / ((k + k0) ** (1.0 / 3.0))
            beta_k = min(1.0, c_storm * eta_k * eta_k)
            beta_k_log = beta_k

            # Bias-corrected RMS base matrix H_0^{(k)} with explicit upper spectral bound
            v_rms = alpha_rms * v_rms + (1.0 - alpha_rms) * (v_track * v_track)
            v_rms_hat = v_rms / (1.0 - alpha_rms ** (k + 1))
            h0_diag = torch.clamp(1.0 / (torch.sqrt(v_rms_hat) + delta_rms), max=max_h0)

            if k == 0 or len(S_buf) == 0:
                d_k = -h0_diag * v_track
            else:
                d_k = -lbfgs_two_loop(v_track, S_buf, Y_buf, h0_diag)

            # Scale-invariant trust-region step cap (independent of network size n)
            x_old = flatten_params(model)
            s_k = eta_k * d_k
            s_norm = torch.norm(s_k)
            if s_norm > max_s_norm:
                s_k = s_k * (max_s_norm / (s_norm + 1e-18))
            x_new = x_old + s_k
            s_norm2 = torch.dot(s_k, s_k).item()

            x_c, t_c, x_i, u_i = sample_batch(batch_size, L, T_final, device, dtype)

            # Sample-aligned double evaluation on independent batch S_{k+1}
            model.zero_grad()
            ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final).backward()
            g_minus = flatten_grads(model)

            assign_params(model, x_new)
            model.zero_grad()
            loss = ks_loss(model, x_c, t_c, x_i, u_i, T_final=T_final)
            loss.backward()
            g_plus = flatten_grads(model)

            v_track = g_plus + (1.0 - beta_k) * (v_track - g_minus)

            # Two-sided safeguard (skip degenerate or non-finite curvature pairs)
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
                    theta_k = (1.0 - eps_curv) * s_norm2 / max(s_norm2 - q_k, 1e-18)
                    theta_k = max(0.0, min(1.0, theta_k))
                    y_k = theta_k * y_hat + (1.0 - theta_k) * (eps_curv * s_k)
                else:
                    upper_triggers += 1
                    scale = (M_curv * q_k) / (y_norm2 + 1e-18)
                    y_k = scale * y_hat
                    if torch.dot(s_k, y_k).item() < eps_curv * s_norm2:
                        y_k = eps_curv * s_k

                S_buf.append(s_k)
                Y_buf.append(y_k)

            ifo_calls += 2 * batch_size
            cur_loss = loss.item()

        if k % eval_every == 0 or k == steps - 1:
            elapsed = time.perf_counter() - t_start
            rel_l2 = eval_rel_l2(model, x_grid, t_grid, u_ref, T_final=T_final)
            peak_mem_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2)
                if device.type == "cuda"
                else 0.0
            )
            row = {
                "optimizer": opt_name,
                "target_params": target_params,
                "actual_params": actual_params,
                "width": width,
                "depth": depth,
                "step": k,
                "ifo_calls": ifo_calls,
                "elapsed_sec": round(elapsed, 4),
                "loss": cur_loss,
                "rel_l2": rel_l2,
                "beta_k": round(beta_k_log, 6),
                "peak_mem_mb": round(peak_mem_mb, 2),
                "lower_triggers": lower_triggers if opt_name == "dorm_lbfgs" else 0,
                "upper_triggers": upper_triggers if opt_name == "dorm_lbfgs" else 0,
            }
            logs.append(row)
            print(
                f"[{opt_name:11s} | n={actual_params:>9d}] step {k:4d} | "
                f"IFO {ifo_calls:7d} | loss {cur_loss:.3e} | L2 {rel_l2:.3e} | "
                f"beta={beta_k_log:.4f} | t={elapsed:6.1f}s | mem={peak_mem_mb:6.1f}MB"
            )

    return logs


# ---------------------------------------------------------------------------
# 8. Colab Execution Entry Point
# ---------------------------------------------------------------------------
def main(cfg: Dict = CONFIG):
    torch.set_default_dtype(torch.float32 if cfg["use_fp32"] else torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | dtype: {torch.get_default_dtype()}")
    print(
        f"DORM/STORM schedule: eta0={cfg['eta0']}, k0={cfg['k0']}, "
        f"c_storm={cfg['c_storm']}, max_h0={cfg['max_h0']}, max_s_norm={cfg['max_s_norm']}"
    )

    print("Generating ETDRK4 reference solution for 1D KS equation...")
    x_np, t_np, u_np = solve_ks_etdrk4(
        L=cfg["L"], Nx=cfg["Nx"], T_final=cfg["T_final"],
        dt=cfg["dt"], save_every=cfg["save_every"],
    )
    TT, XX = np.meshgrid(t_np, x_np, indexing="ij")
    dtype = torch.get_default_dtype()
    ref_data = (
        torch.tensor(XX.reshape(-1, 1), device=device, dtype=dtype),
        torch.tensor(TT.reshape(-1, 1), device=device, dtype=dtype),
        torch.tensor(u_np.reshape(-1, 1), device=device, dtype=dtype),
    )

    all_logs = []
    for n in cfg["sizes"]:
        for opt_name in cfg["opts"]:
            try:
                logs = run_optimizer(
                    opt_name=opt_name,
                    target_params=n,
                    steps=cfg["steps"],
                    batch_size=cfg["batch_size"],
                    ref_data=ref_data,
                    device=device,
                    eta0=cfg["eta0"],
                    k0=cfg["k0"],
                    c_storm=cfg["c_storm"],
                    max_h0=cfg["max_h0"],
                    max_s_norm=cfg["max_s_norm"],
                    L=cfg["L"],
                    T_final=cfg["T_final"],
                    eval_every=cfg["eval_every"],
                    seed=cfg["seed"],
                )
                all_logs.extend(logs)
            except RuntimeError as e:
                print(f"Skipping {opt_name} at n={n} due to runtime error: {e}")

    if all_logs:
        with open(cfg["out_csv"], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_logs[0].keys()))
            writer.writeheader()
            writer.writerows(all_logs)
        print(f"Saved {len(all_logs)} log rows to {cfg['out_csv']}")
    

    from google.colab import files
    files.download(cfg["out_csv"])

main(CONFIG)