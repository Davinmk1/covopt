from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from covopt.allocation import solve_l1_ntz_allocation
from covopt.denoising import (
    ledoit_wolf_shrinkage,
    marchenko_pastur_pdf,
    nco_weights,
    rmt_denoise_covariance,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.6,
        "savefig.dpi": 220,
    }
)


def _build_five_factor_block_cov(
    rng: np.random.Generator,
    n_blocks: int = 5,
    block_size: int = 16,
) -> np.ndarray:
    """5-sector factor covariance (N=80) with heterogeneous annualized vols."""
    n = n_blocks * block_size
    corr = np.full((n, n), 0.08, dtype=np.float64)
    intra_corrs = [0.58, 0.50, 0.44, 0.38, 0.32]
    for b in range(n_blocks):
        s = b * block_size
        e = s + block_size
        corr[s:e, s:e] = intra_corrs[b]
    np.fill_diagonal(corr, 1.0)

    # Annualized asset volatilities in [12%, 28%], scaled to daily covariance.
    ann_vols = rng.uniform(0.12, 0.28, size=n)
    daily_vols = ann_vols / np.sqrt(252.0)
    cov = corr * np.outer(daily_vols, daily_vols)
    return 0.5 * (cov + cov.T)


def _min_var_weights(cov: np.ndarray) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    min_e = float(np.linalg.eigvalsh(sym)[0])
    if min_e < 1e-10:
        sym = sym + (1e-10 - min_e) * np.eye(sym.shape[0])
    w = np.linalg.solve(sym, np.ones(sym.shape[0], dtype=np.float64))
    return w / float(np.sum(w))


def run_experiment_1_rmt_and_oos_cov() -> dict[str, object]:
    """Experiment 1: MP spectral separation (N=80, T=240) + 200-trial OOS min-var benchmark."""
    rng = np.random.default_rng(202601)
    n_assets = 80
    t_obs = 240
    n_trials = 200
    true_cov = _build_five_factor_block_cov(rng, n_blocks=5, block_size=16)

    w_oracle = _min_var_weights(true_cov)
    oracle_ann_vol = float(np.sqrt(w_oracle @ true_cov @ w_oracle) * np.sqrt(252.0))
    true_frob = float(np.linalg.norm(true_cov, ord="fro"))

    # Single representative draw for panel (a) spectrum illustration.
    sample_rets_a = rng.multivariate_normal(np.zeros(n_assets), true_cov, size=t_obs)
    sample_cov_a = np.cov(sample_rets_a, rowvar=False, ddof=1)
    rmt_a = rmt_denoise_covariance(sample_cov_a, n_obs=t_obs)

    # 200-trial out-of-sample covariance estimation and min-var benchmark.
    methods_cov = ("sample", "ledoit_wolf", "rmt")
    methods_port = ("sample", "ledoit_wolf", "rmt", "nco")
    frob_rel: dict[str, list[float]] = {m: [] for m in methods_cov}
    oos_ann_vol: dict[str, list[float]] = {m: [] for m in methods_port}
    detected_signals: list[int] = []

    for _ in range(n_trials):
        rets = rng.multivariate_normal(np.zeros(n_assets), true_cov, size=t_obs)
        s_cov = np.cov(rets, rowvar=False, ddof=1)
        lw_res = ledoit_wolf_shrinkage(rets, target="constant_correlation")
        rmt_res = rmt_denoise_covariance(s_cov, n_obs=t_obs)
        nco_res = nco_weights(s_cov, n_clusters=5)
        detected_signals.append(rmt_res.n_signals)

        cov_map = {
            "sample": s_cov,
            "ledoit_wolf": lw_res.covariance,
            "rmt": rmt_res.covariance,
        }
        for name, est in cov_map.items():
            frob_rel[name].append(float(np.linalg.norm(est - true_cov, ord="fro")) / true_frob)
            w = _min_var_weights(est)
            oos_ann_vol[name].append(float(np.sqrt(w @ true_cov @ w) * np.sqrt(252.0)))

        w_nco = nco_res.weights
        oos_ann_vol["nco"].append(float(np.sqrt(w_nco @ true_cov @ w_nco) * np.sqrt(252.0)))

    # Plot 2-panel publication figure (Panel a: MP spectrum + inset; Panel b: OOS vol & Frob).
    fig = plt.figure(figsize=(11.5, 5.2))
    gs = GridSpec(
        2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.42
    )

    ax_spec = fig.add_subplot(gs[:, 0])
    eigs = rmt_a.raw_eigenvalues
    bulk = eigs[eigs <= rmt_a.lambda_plus]
    signals = eigs[eigs > rmt_a.lambda_plus]

    bins_bulk = np.linspace(0.0, max(rmt_a.lambda_plus * 1.15, float(bulk.max()) + 0.05), 24)
    weights_all = np.full_like(bulk, 1.0 / (n_assets * (bins_bulk[1] - bins_bulk[0])))
    hist_counts, _, _ = ax_spec.hist(
        bulk,
        bins=bins_bulk,
        weights=weights_all,
        color="#4c72b0",
        alpha=0.72,
        edgecolor="#ffffff",
        linewidth=0.5,
        label=f"Bulk noise ({bulk.size} eigenvalues)",
    )

    # Mark separated signal spikes cleanly along the eigenvalue axis.
    spike_height = 0.08
    ax_spec.vlines(
        signals,
        0.0,
        spike_height,
        color="#c44e52",
        linewidth=2.2,
        label=f"Signal spikes ({signals.size} detected)",
    )
    ax_spec.scatter(
        signals,
        np.full_like(signals, spike_height),
        color="#c44e52",
        s=28,
        zorder=5,
    )

    x_mp = np.linspace(1e-4, rmt_a.lambda_plus * 1.15, 600)
    bulk_frac = bulk.size / float(n_assets)
    y_mp = bulk_frac * marchenko_pastur_pdf(x_mp, rmt_a.sigma2, rmt_a.q)
    ax_spec.plot(
        x_mp,
        y_mp,
        color="#1a1a1a",
        linewidth=1.8,
        label=f"Marchenko-Pastur fit ($\\hat{{\\sigma}}^2$={rmt_a.sigma2:.2f}, q={rmt_a.q:.2f})",
    )
    ax_spec.axvline(
        rmt_a.lambda_plus,
        color="#c44e52",
        linestyle="--",
        linewidth=1.3,
        label=f"Bulk edge $\\lambda_+$ = {rmt_a.lambda_plus:.2f}",
    )

    y_top = max(float(y_mp.max()), float(hist_counts.max())) * 1.18
    ax_spec.set_xlim(0.0, float(signals.max()) * 1.08)
    ax_spec.set_ylim(0.0, y_top * 1.08)
    ax_spec.set_xlabel("Sample correlation eigenvalue $\\lambda$")
    ax_spec.set_ylabel("Spectral density")
    ax_spec.set_title("(a) Marchenko-Pastur Spectral Separation (N=80, T=240)")
    ax_spec.grid(True, axis="y", alpha=0.5)
    ax_spec.legend(loc="upper right")

    # Zoomed inset over the noise bulk to show exact semicircle fit.
    ax_ins = inset_axes(ax_spec, width="46%", height="42%", loc="center right", borderpad=1.4)
    ax_ins.hist(
        bulk,
        bins=bins_bulk,
        weights=weights_all,
        color="#4c72b0",
        alpha=0.72,
        edgecolor="#ffffff",
        linewidth=0.4,
    )
    ax_ins.plot(x_mp, y_mp, color="#1a1a1a", linewidth=1.4)
    ax_ins.axvline(rmt_a.lambda_plus, color="#c44e52", linestyle="--", linewidth=1.1)
    ax_ins.set_xlim(0.0, rmt_a.lambda_plus * 1.18)
    ax_ins.set_ylim(0.0, y_top)
    ax_ins.set_title("Bulk zoom", fontsize=8.5, pad=3)
    ax_ins.tick_params(labelsize=7.5)
    ax_ins.grid(True, axis="y", alpha=0.4)

    # Panel (b) top: OOS min-var annualized volatility.
    ax_vol = fig.add_subplot(gs[0, 1])
    port_labels = ["Sample", "Ledoit-Wolf", "RMT", "NCO"]
    port_keys = ["sample", "ledoit_wolf", "rmt", "nco"]
    vol_means = [100.0 * float(np.mean(oos_ann_vol[k])) for k in port_keys]
    vol_stds = [100.0 * float(np.std(oos_ann_vol[k])) for k in port_keys]
    colors_port = ["#8c8c8c", "#4c72b0", "#2f8f83", "#dd8452"]

    x_pos = np.arange(len(port_labels))
    bars_vol = ax_vol.bar(
        x_pos,
        vol_means,
        yerr=vol_stds,
        capsize=3.5,
        width=0.58,
        color=colors_port,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
    )
    ax_vol.axhline(
        100.0 * oracle_ann_vol,
        color="#1a1a1a",
        linestyle=":",
        linewidth=1.3,
        label=f"Oracle min-var ({100.0 * oracle_ann_vol:.2f}%)",
    )
    for bar, val in zip(bars_vol, vol_means, strict=True):
        ax_vol.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(vol_stds) + 0.15,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax_vol.set_xticks(x_pos)
    ax_vol.set_xticklabels(port_labels)
    ax_vol.set_ylabel("OOS Min-Var Vol (%)")
    ax_vol.set_ylim(100.0 * oracle_ann_vol * 0.85, max(vol_means) + max(vol_stds) + 1.2)
    ax_vol.set_title("(b) 200-Trial OOS Min-Var Volatility & Frobenius Error")
    ax_vol.grid(True, axis="y", alpha=0.5)
    ax_vol.legend(loc="upper right")

    # Panel (b) bottom: Relative Frobenius error.
    ax_frob = fig.add_subplot(gs[1, 1])
    cov_labels = ["Sample", "Ledoit-Wolf", "RMT"]
    cov_keys = ["sample", "ledoit_wolf", "rmt"]
    frob_means = [float(np.mean(frob_rel[k])) for k in cov_keys]
    frob_stds = [float(np.std(frob_rel[k])) for k in cov_keys]
    colors_cov = ["#8c8c8c", "#4c72b0", "#2f8f83"]

    x_cov = np.arange(len(cov_labels))
    bars_frob = ax_frob.bar(
        x_cov,
        frob_means,
        yerr=frob_stds,
        capsize=3.5,
        width=0.50,
        color=colors_cov,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
    )
    for bar, val in zip(bars_frob, frob_means, strict=True):
        ax_frob.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(frob_stds) + 0.012,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax_frob.set_xticks(x_cov)
    ax_frob.set_xticklabels(cov_labels)
    ax_frob.set_ylabel(r"Rel. Error $\|\hat{\Sigma}-\Sigma\|_F / \|\Sigma\|_F$")
    ax_frob.set_ylim(0.0, max(frob_means) + max(frob_stds) + 0.08)
    ax_frob.grid(True, axis="y", alpha=0.5)

    out_path = FIG_DIR / "rmt_and_oos_cov.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_assets": n_assets,
        "t_obs": t_obs,
        "q": n_assets / float(t_obs),
        "n_trials": n_trials,
        "oracle_ann_vol_pct": round(100.0 * oracle_ann_vol, 4),
        "representative_spectrum": {
            "sigma2_fit": round(rmt_a.sigma2, 5),
            "lambda_plus": round(rmt_a.lambda_plus, 5),
            "n_signals_detected": rmt_a.n_signals,
            "top_6_eigenvalues": [round(float(v), 4) for v in rmt_a.raw_eigenvalues[:6]],
        },
        "mean_signals_detected": round(float(np.mean(detected_signals)), 3),
        "oos_ann_vol_pct": {
            k: {
                "mean": round(100.0 * float(np.mean(oos_ann_vol[k])), 4),
                "std": round(100.0 * float(np.std(oos_ann_vol[k])), 4),
            }
            for k in port_keys
        },
        "relative_frobenius_error": {
            k: {
                "mean": round(float(np.mean(frob_rel[k])), 4),
                "std": round(float(np.std(frob_rel[k])), 4),
            }
            for k in cov_keys
        },
        "figure": str(out_path),
    }


def run_experiment_2_ntz_turnover_frontier() -> dict[str, object]:
    """Experiment 2: 500-step multi-period rebalancing comparing Naive Markowitz vs L1 NTZ."""
    rng = np.random.default_rng(202602)
    n_assets = 12
    n_steps = 500
    gamma = 12.0
    w_max = 0.25
    max_gross = 1.50

    # 3-factor daily covariance with ~1.4% mean daily asset volatility.
    loadings = rng.normal(0.0, 0.55, size=(n_assets, 3))
    idio = rng.uniform(0.65, 1.10, size=n_assets)
    raw_cov = loadings @ loadings.T + np.diag(idio)
    d = np.sqrt(np.diag(raw_cov))
    corr = raw_cov / np.outer(d, d)
    daily_vols = rng.uniform(0.011, 0.018, size=n_assets)
    true_cov = corr * np.outer(daily_vols, daily_vols)
    true_cov = 0.5 * (true_cov + true_cov.T)

    # Persistent AR(1) expected-return signal + noisy daily forecast; returns use true alpha.
    phi = 0.88
    alpha_std = 0.0010
    obs_noise_std = 0.0008
    true_alphas = np.zeros((n_steps, n_assets), dtype=np.float64)
    alpha_hat = np.zeros((n_steps, n_assets), dtype=np.float64)
    state = rng.normal(0.0, alpha_std, size=n_assets)
    for t in range(n_steps):
        state = phi * state + np.sqrt(1.0 - phi * phi) * rng.normal(0.0, alpha_std, size=n_assets)
        true_alphas[t] = state
        alpha_hat[t] = state + rng.normal(0.0, obs_noise_std, size=n_assets)

    realized_returns = true_alphas + rng.multivariate_normal(
        np.zeros(n_assets), true_cov, size=n_steps
    )

    tc_bps_grid = [0.0, 2.0, 5.0, 8.0, 12.0, 16.0, 20.0]

    # Solve Naive Markowitz path once (independent of tc), then evaluate net P&L at every tc level.
    w_naive_path = np.zeros((n_steps, n_assets), dtype=np.float64)
    naive_turnovers = np.zeros(n_steps, dtype=np.float64)
    w_prev = np.zeros(n_assets, dtype=np.float64)
    for t in range(n_steps):
        res = solve_l1_ntz_allocation(
            alpha_hat[t],
            true_cov,
            w_prev,
            gamma=gamma,
            c_tc=0.0,
            w_max=w_max,
            max_gross_leverage=max_gross,
        )
        w_naive_path[t] = res.weights
        naive_turnovers[t] = res.turnover
        w_prev = res.weights

    naive_gross_pnl = np.sum(w_naive_path * realized_returns, axis=1)
    naive_mean_to = float(np.mean(naive_turnovers))

    records: list[dict[str, float]] = []
    for bps in tc_bps_grid:
        tc = bps * 1e-4

        naive_net = naive_gross_pnl - tc * naive_turnovers
        naive_sharpe = float(
            np.mean(naive_net) / np.std(naive_net, ddof=1) * np.sqrt(252.0)
        )

        # L1 NTZ allocator incorporating exact linear transaction cost.
        w_ntz_path = np.zeros((n_steps, n_assets), dtype=np.float64)
        ntz_turnovers = np.zeros(n_steps, dtype=np.float64)
        w_prev = np.zeros(n_assets, dtype=np.float64)
        for t in range(n_steps):
            res = solve_l1_ntz_allocation(
                alpha_hat[t],
                true_cov,
                w_prev,
                gamma=gamma,
                c_tc=tc,
                w_max=w_max,
                max_gross_leverage=max_gross,
            )
            w_ntz_path[t] = res.weights
            ntz_turnovers[t] = res.turnover
            w_prev = res.weights

        ntz_gross = np.sum(w_ntz_path * realized_returns, axis=1)
        ntz_net = ntz_gross - tc * ntz_turnovers
        ntz_sharpe = float(np.mean(ntz_net) / np.std(ntz_net, ddof=1) * np.sqrt(252.0))
        ntz_mean_to = float(np.mean(ntz_turnovers))
        to_reduction_pct = (1.0 - ntz_mean_to / naive_mean_to) * 100.0

        records.append(
            {
                "tc_bps": bps,
                "naive_net_sharpe": round(naive_sharpe, 4),
                "ntz_net_sharpe": round(ntz_sharpe, 4),
                "sharpe_gain": round(ntz_sharpe - naive_sharpe, 4),
                "naive_daily_turnover": round(naive_mean_to, 4),
                "ntz_daily_turnover": round(ntz_mean_to, 4),
                "turnover_reduction_pct": round(to_reduction_pct, 2),
            }
        )

    # Plot 2-panel frontier figure.
    fig, (ax_sh, ax_to) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    xs = [r["tc_bps"] for r in records]
    naive_sh = [r["naive_net_sharpe"] for r in records]
    ntz_sh = [r["ntz_net_sharpe"] for r in records]
    naive_to = [r["naive_daily_turnover"] for r in records]
    ntz_to = [r["ntz_daily_turnover"] for r in records]

    ax_sh.plot(
        xs,
        naive_sh,
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        linestyle="--",
        color="#7f7f7f",
        label="Naive Markowitz",
    )
    ax_sh.plot(
        xs,
        ntz_sh,
        marker="s",
        markersize=5.5,
        linewidth=2.0,
        color="#2f8f83",
        label="L1 NTZ Convex Allocator",
    )
    ax_sh.fill_between(xs, naive_sh, ntz_sh, color="#2f8f83", alpha=0.12)
    ax_sh.set_xlabel("One-way transaction cost (bps)")
    ax_sh.set_ylabel("Net-of-cost annualized Sharpe")
    ax_sh.set_title("(a) Net Sharpe vs Transaction Cost (500 Steps)")
    ax_sh.grid(True, alpha=0.5)
    ax_sh.legend(loc="lower left")

    ax_to.plot(
        xs,
        naive_to,
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        linestyle="--",
        color="#7f7f7f",
        label="Naive Markowitz",
    )
    ax_to.plot(
        xs,
        ntz_to,
        marker="s",
        markersize=5.5,
        linewidth=2.0,
        color="#c44e52",
        label="L1 NTZ Convex Allocator",
    )
    for rec in records:
        if rec["tc_bps"] in (5.0, 12.0, 20.0):
            dx_pts = 14 if rec["tc_bps"] < 20.0 else -6
            ax_to.annotate(
                f"-{rec['turnover_reduction_pct']:.0f}%",
                xy=(rec["tc_bps"], rec["ntz_daily_turnover"]),
                xytext=(dx_pts, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8.2,
                color="#8c2d30",
                fontweight="bold",
            )
    ax_to.set_xlabel("One-way transaction cost (bps)")
    ax_to.set_ylabel(r"Mean daily L1 turnover $\|w_t - w_{t-1}\|_1$")
    ax_to.set_ylim(0.0, max(naive_to) * 1.18)
    ax_to.set_title("(b) Realized Turnover Reduction Across Cost Levels")
    ax_to.grid(True, alpha=0.5)
    ax_to.legend(loc="center right")

    fig.tight_layout()
    out_path = FIG_DIR / "ntz_turnover_frontier.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_assets": n_assets,
        "n_steps": n_steps,
        "gamma": gamma,
        "w_max": w_max,
        "max_gross_leverage": max_gross,
        "frontier": records,
        "figure": str(out_path),
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    exp1 = run_experiment_1_rmt_and_oos_cov()
    exp2 = run_experiment_2_ntz_turnover_frontier()
    payload = {
        "experiment_1_rmt_and_oos_cov": exp1,
        "experiment_2_ntz_turnover_frontier": exp2,
    }
    json_path = FIG_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
