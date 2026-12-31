import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

try:
    import scienceplots  # pip install SciencePlots
    plt.style.use(["science", "no-latex"])
except ImportError:
    plt.rcParams.update({
        "font.family": "serif",
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

# ===========================================================================
# 1. 3D Gross-Pitaevskii PINN Architecture (d ≈ 10^4 parameters)
# ===========================================================================
class GPE3DPINN(nn.Module):
    """
    Smooth tanh MLP mapping (x, y, z) -> (psi_re, psi_im).
    With hidden_dim=56 and 3 hidden layers, total params = 9,970 (≈ 1e4).
    """
    def __init__(self, in_dim=3, hidden_dim=56, out_dim=2, num_hidden=3):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, xyz):
        return self.net(xyz)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def get_flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat_params(model, flat):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[offset:offset + n].view_as(p))
        offset += n


def get_flat_grad(model):
    return torch.cat([
        p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
        for p in model.parameters()
    ])


# ===========================================================================
# 2. 3D Gross-Pitaevskii PDE Residual & Loss
#    (-1/2 Δ + V(r) + g |ψ|^2 - μ) ψ = 0,  with V(r) = 1/2 (x^2 + y^2 + z^2)
# ===========================================================================
def sample_collocation(n_points, domain=(-3.0, 3.0), device="cpu", generator=None):
    lo, hi = domain
    return lo + (hi - lo) * torch.rand((n_points, 3), device=device, generator=generator)


def gpe3d_pde_loss(model, xyz, g_coupling=1.0, mu=2.0, bc_weight=1.0):
    xyz = xyz.detach().requires_grad_(True)
    out = model(xyz)
    u, v = out[:, 0:1], out[:, 1:2]

    grad_u = torch.autograd.grad(u, xyz, torch.ones_like(u), create_graph=True)[0]
    grad_v = torch.autograd.grad(v, xyz, torch.ones_like(v), create_graph=True)[0]

    lap_u = torch.zeros_like(u)
    lap_v = torch.zeros_like(v)
    for d in range(3):
        lap_u += torch.autograd.grad(grad_u[:, d:d+1], xyz, torch.ones_like(u), create_graph=True)[0][:, d:d+1]
        lap_v += torch.autograd.grad(grad_v[:, d:d+1], xyz, torch.ones_like(v), create_graph=True)[0][:, d:d+1]

    r2 = torch.sum(xyz ** 2, dim=1, keepdim=True)
    V = 0.5 * r2
    rho = u ** 2 + v ** 2

    res_u = -0.5 * lap_u + (V + g_coupling * rho - mu) * u
    res_v = -0.5 * lap_v + (V + g_coupling * rho - mu) * v
    pde_loss = torch.mean(res_u ** 2 + res_v ** 2)

    norm_penalty = (torch.mean(rho) - 0.15) ** 2
    return pde_loss + bc_weight * norm_penalty


# ===========================================================================
# 3. DORM L-BFGS Optimizer (Two-Sided Safeguard + RMS Scaling + STORM)
# ===========================================================================
def two_loop_recursion(g, s_hist, y_hist, rms_scale):
    q = g.clone()
    m = len(s_hist)
    if m == 0:
        return -g / rms_scale

    alphas = []
    rhos = [1.0 / (torch.dot(y_hist[i], s_hist[i]).item() + 1e-12) for i in range(m)]
    for i in range(m - 1, -1, -1):
        a = rhos[i] * torch.dot(s_hist[i], q).item()
        alphas.append(a)
        q = q - a * y_hist[i]
    alphas.reverse()

    sy_last = torch.dot(s_hist[-1], y_hist[-1]).item()
    yy_last = torch.dot(y_hist[-1], y_hist[-1]).item()
    gamma = max(1e-6, min(1e2, sy_last / (yy_last + 1e-12)))

    # Apply RMS preconditioner on every iteration inside the initial Hessian scaling
    r = (gamma / (rms_scale + 1e-6)) * q

    for i in range(m):
        beta = rhos[i] * torch.dot(y_hist[i], r).item()
        r = r + s_hist[i] * (alphas[i] - beta)
    return -r


def run_dorm_lbfgs_gpe3d(
    eps=1e-2,
    M=1e3,
    alpha=0.95,
    c=0.1,
    n_iters=500,
    batch_size=512,
    history_size=10,
    lr=1e-2,           # reduced from 0.15 for second-order Laplacian stability
    max_step_norm=1.0, # tightened from 10.0 to prevent blow-ups
    seed=42,
    device="cpu",
):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)

    model = GPE3DPINN(in_dim=3, hidden_dim=56, out_dim=2, num_hidden=3).to(device)
    n_params = count_params(model)

    eval_xyz = sample_collocation(2048, device=device, generator=gen)

    s_hist, y_hist = [], []
    lower_triggers, upper_triggers, skipped_pairs = 0, 0, 0

    theta = get_flat_params(model)
    v_rms = torch.zeros_like(theta)

    # Initial gradient estimate
    xyz = sample_collocation(batch_size, device=device, generator=gen)
    model.zero_grad()
    loss0 = gpe3d_pde_loss(model, xyz)
    loss0.backward()
    d = get_flat_grad(model)

    for k in range(n_iters):
        # RMS preconditioner update (decay rate alpha)
        v_rms = alpha * v_rms + (1.0 - alpha) * (d ** 2)
        rms_scale = torch.sqrt(v_rms) + 1e-6

        # Safeguarded two-loop L-BFGS direction with RMS scaling
        p = two_loop_recursion(d, s_hist, y_hist, rms_scale)
        p_norm = torch.norm(p).item()
        if not np.isfinite(p_norm):
            return dict(
                n_params=n_params, eps=eps, M=M, alpha=alpha, c=c,
                final_loss=float("nan"),
                lower_triggers=lower_triggers, upper_triggers=upper_triggers,
                skipped_pairs=skipped_pairs, total_steps=k + 1,
                trigger_pct=100.0 * (lower_triggers + upper_triggers) / (k + 1),
            )
        if p_norm > max_step_norm:
            p = p * (max_step_norm / p_norm)

        # Parameter step
        s = lr * p
        theta_next = theta + s
        set_flat_params(model, theta_next)

        # Draw new collocation batch for STORM estimator
        xyz_next = sample_collocation(batch_size, device=device, generator=gen)

        # g(theta_{k+1}; xi_{k+1})
        model.zero_grad()
        loss_next = gpe3d_pde_loss(model, xyz_next)
        if not torch.isfinite(loss_next):
            return dict(
                n_params=n_params, eps=eps, M=M, alpha=alpha, c=c,
                final_loss=float("nan"),
                lower_triggers=lower_triggers, upper_triggers=upper_triggers,
                skipped_pairs=skipped_pairs, total_steps=k + 1,
                trigger_pct=100.0 * (lower_triggers + upper_triggers) / (k + 1),
            )
        loss_next.backward()
        g_next = get_flat_grad(model)

        # g(theta_k; xi_{k+1})
        set_flat_params(model, theta)
        model.zero_grad()
        loss_prev_same = gpe3d_pde_loss(model, xyz_next)
        if not torch.isfinite(loss_prev_same):
            return dict(
                n_params=n_params, eps=eps, M=M, alpha=alpha, c=c,
                final_loss=float("nan"),
                lower_triggers=lower_triggers, upper_triggers=upper_triggers,
                skipped_pairs=skipped_pairs, total_steps=k + 1,
                trigger_pct=100.0 * (lower_triggers + upper_triggers) / (k + 1),
            )
        loss_prev_same.backward()
        g_prev_same = get_flat_grad(model)

        # Restore theta_{k+1}
        set_flat_params(model, theta_next)

        # STORM variance-reduced gradient estimate (parameter c)
        step_sq = float(torch.dot(s, s).item())
        beta_storm = min(1.0, c * (lr ** 2) / (1.0 + k) ** (1.0 / 3.0))
        d_next = g_next + (1.0 - beta_storm) * (d - g_prev_same)

        # Curvature pair (s_k, y_k)
        y = d_next - d
        sy = float(torch.dot(s, y).item())

        # Two-sided curvature safeguard (never skips a pair)
        if step_sq > 1e-16 and np.isfinite(sy):
            lower = eps * step_sq
            upper = M * step_sq
            if sy < lower:
                y = y + ((lower - sy) / step_sq) * s
                lower_triggers += 1
            elif sy > upper:
                y = y - ((sy - upper) / step_sq) * s
                upper_triggers += 1
            s_hist.append(s.detach())
            y_hist.append(y.detach())
            if len(s_hist) > history_size:
                s_hist.pop(0)
                y_hist.pop(0)

        theta = theta_next
        d = d_next

    model.zero_grad()
    final_loss = float(gpe3d_pde_loss(model, eval_xyz).item())
    if not np.isfinite(final_loss):
        final_loss = float("nan")
    trig_pct = 100.0 * (lower_triggers + upper_triggers) / n_iters

    return dict(
        n_params=n_params,
        eps=eps,
        M=M,
        alpha=alpha,
        c=c,
        final_loss=final_loss,
        lower_triggers=lower_triggers,
        upper_triggers=upper_triggers,
        skipped_pairs=skipped_pairs,
        total_steps=n_iters,
        trigger_pct=trig_pct,
    )


# ===========================================================================
# 4. Plotting: Paired 2x2 SciencePlots Heatmap
# ===========================================================================
def annotate_heatmap(ax, grid, fmt="{:.3f}", sci_thresh=None):
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            val = grid[i, j]
            if not np.isfinite(val):
                txt = "NaN"
                color = "black"
            elif sci_thresh is not None and val >= sci_thresh:
                txt = f"{val:.1e}"
                color = "white"
            else:
                txt = fmt.format(val)
                color = "white"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=color)


def draw_default_box(ax, row_vals, col_vals, default_r, default_c):
    if default_r in row_vals and default_c in col_vals:
        di = list(row_vals).index(default_r)
        dj = list(col_vals).index(default_c)
        rect = plt.Rectangle(
            (dj - 0.5, di - 0.5), 1, 1,
            fill=False, edgecolor="#FF2C00", linewidth=2.0, zorder=10,
        )
        ax.add_patch(rect)


def plot_gpe3d_ablation_2x2(
    df1, df2,
    default_eps, default_M,
    default_alpha, default_c,
    out_prefix="fig_gpe3d_ablation_2x2",
):
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8))

    # --- Heatmap A (Top Row): (eps, M) ---
    c1 = df1.pivot(index="eps", columns="M", values="final_loss")
    t1 = df1.pivot(index="eps", columns="M", values="trigger_pct")

    log_c1 = np.where(np.isfinite(c1.values) & (c1.values > 0), np.log10(np.clip(c1.values, 1e-12, None)), np.nan)
    im00 = axes[0, 0].imshow(log_c1, cmap="viridis_r", aspect="auto")
    axes[0, 0].set_title(r"3D GPE ($10^4$): Final Loss $\log_{10}\mathcal{L}$ vs. $(\varepsilon, M)$")
    fig.colorbar(im00, ax=axes[0, 0], label=r"$\log_{10}\mathcal{L}$")
    annotate_heatmap(axes[0, 0], c1.values, fmt="{:.3f}", sci_thresh=1.0)

    im01 = axes[0, 1].imshow(t1.values, cmap="magma_r", vmin=0, vmax=100, aspect="auto")
    axes[0, 1].set_title(r"3D GPE ($10^4$): Trigger Rate (%) vs. $(\varepsilon, M)$")
    fig.colorbar(im01, ax=axes[0, 1], label="Triggered Steps (%)")
    annotate_heatmap(axes[0, 1], t1.values, fmt="{:.0f}%")

    for ax in axes[0]:
        ax.set_xticks(range(len(c1.columns)))
        ax.set_xticklabels([f"{m:.0e}" for m in c1.columns])
        ax.set_yticks(range(len(c1.index)))
        ax.set_yticklabels([f"{e:.0e}" for e in c1.index])
        ax.set_xlabel(r"Upper Bound $M$")
        ax.set_ylabel(r"Lower Bound $\varepsilon$")
        draw_default_box(ax, c1.index, c1.columns, default_eps, default_M)

    # --- Heatmap B (Bottom Row): (alpha, c) ---
    c2 = df2.pivot(index="alpha", columns="c", values="final_loss")
    t2 = df2.pivot(index="alpha", columns="c", values="trigger_pct")

    log_c2 = np.where(np.isfinite(c2.values) & (c2.values > 0), np.log10(np.clip(c2.values, 1e-12, None)), np.nan)
    im10 = axes[1, 0].imshow(log_c2, cmap="viridis_r", aspect="auto")
    axes[1, 0].set_title(r"3D GPE ($10^4$): Final Loss $\log_{10}\mathcal{L}$ vs. $(\alpha, c)$")
    fig.colorbar(im10, ax=axes[1, 0], label=r"$\log_{10}\mathcal{L}$")
    annotate_heatmap(axes[1, 0], c2.values, fmt="{:.3f}", sci_thresh=1.0)

    im11 = axes[1, 1].imshow(t2.values, cmap="magma_r", vmin=0, vmax=100, aspect="auto")
    axes[1, 1].set_title(r"3D GPE ($10^4$): Trigger Rate (%) vs. $(\alpha, c)$")
    fig.colorbar(im11, ax=axes[1, 1], label="Triggered Steps (%)")
    annotate_heatmap(axes[1, 1], t2.values, fmt="{:.0f}%")

    for ax in axes[1]:
        ax.set_xticks(range(len(c2.columns)))
        ax.set_xticklabels([f"{cv:g}" for cv in c2.columns])
        ax.set_yticks(range(len(c2.index)))
        ax.set_yticklabels([f"{a:g}" for a in c2.index])
        ax.set_xlabel(r"STORM Constant $c$")
        ax.set_ylabel(r"RMS Decay Rate $\alpha$")
        draw_default_box(ax, c2.index, c2.columns, default_alpha, default_c)

    fig.tight_layout()
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png", dpi=220)
    print(f"\nSaved {out_prefix}.pdf and {out_prefix}.png")


# ===========================================================================
# 5. Main Entrypoint: Run Both 5x5 Sweeps
# ===========================================================================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running 3D GPE (d ≈ 10^4) ablation sweeps on device: {device}\n")

    default_eps, default_M = 1e-2, 1e3
    default_alpha, default_c = 0.95, 0.1
    n_iters = 500
    lr = 1e-2

    eps_grid = [1e-4, 1e-3, 1e-2, 1e-1, 1e0]
    M_grid = [1e1, 1e2, 1e3, 1e4, 1e5]

    alpha_grid = [0.80, 0.90, 0.95, 0.99, 0.999]
    c_grid = [0.01, 0.05, 0.1, 0.5, 1.0]

    # --- Sweep A: (eps, M) ---
    print("=== Sweep A: Safeguard Bounds (eps, M) ===")
    rows_a = []
    for eps in eps_grid:
        for M in M_grid:
            t0 = time.perf_counter()
            res = run_dorm_lbfgs_gpe3d(
                eps=eps, M=M, alpha=default_alpha, c=default_c,
                n_iters=n_iters, lr=lr, device=device,
            )
            elapsed = time.perf_counter() - t0
            res["elapsed_sec"] = elapsed
            rows_a.append(res)
            print(
                f"eps={eps:.0e}, M={M:.0e} | loss={res['final_loss']:.4f} "
                f"| L/U={res['lower_triggers']:3d}/{res['upper_triggers']:3d} "
                f"({res['trigger_pct']:5.1f}%) | {elapsed:.1f}s"
            )
    df1 = pd.DataFrame(rows_a)
    df1.to_csv("gpe3d_ablation_eps_M.csv", index=False)
    print("Saved gpe3d_ablation_eps_M.csv\n")

    # --- Sweep B: (alpha, c) ---
    print("=== Sweep B: RMS Decay Rate vs. STORM Constant (alpha, c) ===")
    rows_b = []
    for alpha in alpha_grid:
        for c in c_grid:
            t0 = time.perf_counter()
            res = run_dorm_lbfgs_gpe3d(
                eps=default_eps, M=default_M, alpha=alpha, c=c,
                n_iters=n_iters, lr=lr, device=device,
            )
            elapsed = time.perf_counter() - t0
            res["elapsed_sec"] = elapsed
            rows_b.append(res)
            print(
                f"alpha={alpha:<5g}, c={c:<4g} | loss={res['final_loss']:.4f} "
                f"| L/U={res['lower_triggers']:3d}/{res['upper_triggers']:3d} "
                f"({res['trigger_pct']:5.1f}%) | {elapsed:.1f}s"
            )
    df2 = pd.DataFrame(rows_b)
    df2.to_csv("gpe3d_ablation_alpha_c.csv", index=False)
    print("Saved gpe3d_ablation_alpha_c.csv\n")

    plot_gpe3d_ablation_2x2(
        df1, df2,
        default_eps=default_eps, default_M=default_M,
        default_alpha=default_alpha, default_c=default_c,
    )

if __name__ == "__main__":
    main()
