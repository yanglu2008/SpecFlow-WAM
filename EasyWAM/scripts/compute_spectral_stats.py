"""Offline spectral diagnostics & scale-normalization stats generator for SpecFlow-WAM.

Reads LeRobot v3.0 parquet episodes directly (no video decoding), applies the exact
EasyWAM min/max action normalization from ``dataset_stats.json``, slices all training
action chunks of length ``H`` (including optional tail-padded windows matching training),
and computes:
  1. Cumulative spectral energy curve rho(m) overall, by translation/rotation groups, and per dim.
  2. Reconstruction RMSE comparison: DCT(m) vs. Temporal Downsample + Linear Interp.
  3. Coarse/Fine scale normalization stats (coarse_mean, coarse_std, fine_std) saved to JSON.
  4. Diagnostic PNG figure for quick inspection & paper plotting.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from data.lerobot.utils.normalizer import SingleFieldLinearNormalizer
from model.component.spectral_decomposer import SpectralDecomposer


def load_easywam_action_normalizer(
    stats_json_path: Path, norm_mode: str = "min/max"
) -> SingleFieldLinearNormalizer:
    with stats_json_path.open("r", encoding="utf-8") as f:
        raw_stats = json.load(f)
    action_stats = raw_stats["action"]["default"]
    cur_stats = {
        k.removeprefix("global_"): torch.tensor(v, dtype=torch.float32)
        for k, v in action_stats.items()
        if k.startswith("global_")
    }
    return SingleFieldLinearNormalizer(stats=cur_stats, mode=norm_mode)


def load_normalized_action_chunks(
    dataset_dirs: Sequence[Path],
    normalizer: SingleFieldLinearNormalizer,
    horizon: int,
    delta_mask: Sequence[bool],
    include_tail_padding: bool = True,
    stride: int = 1,
) -> tuple[torch.Tensor, dict]:
    """Extract normalized action chunks [N, H, D] matching EasyWAM training windows."""
    chunks: List[np.ndarray] = []
    suite_counts = {}
    delta_mask_np = np.asarray(delta_mask, dtype=bool)
    total_episodes = 0
    total_frames = 0

    for ds_dir in dataset_dirs:
        parquet_files = sorted((ds_dir / "data").glob("chunk-*/file-*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found under {ds_dir / 'data'}")

        suite_chunks = 0
        for pf in parquet_files:
            table = pq.read_table(pf, columns=["action", "episode_index"])
            actions = np.stack(table["action"].to_numpy(zero_copy_only=False)).astype(
                np.float32
            )
            ep_ids = table["episode_index"].to_numpy(zero_copy_only=False)
            total_frames += len(actions)

            # Split contiguous episodes
            split_pts = np.flatnonzero(np.diff(ep_ids) != 0) + 1
            ep_slices = np.split(actions, split_pts)
            total_episodes += len(ep_slices)

            for ep_act in ep_slices:
                L = len(ep_act)
                if L == 0:
                    continue
                if include_tail_padding:
                    # Match EasyWAM: every frame t in 0..L-1 starts a chunk of length H;
                    # padded tail steps repeat last action, then delta dims at padded steps are set to 0.0.
                    pad_len = horizon - 1
                    pad_tail = np.repeat(ep_act[-1:], pad_len, axis=0)
                    pad_tail[:, delta_mask_np] = 0.0
                    ep_padded = np.concatenate([ep_act, pad_tail], axis=0)
                    # Sliding windows [L, H, D]
                    win = np.lib.stride_tricks.sliding_window_view(
                        ep_padded, window_shape=horizon, axis=0
                    )  # [L, D, H]
                    win = np.transpose(win, (0, 2, 1))[::stride].copy()
                else:
                    if L < horizon:
                        continue
                    win = np.lib.stride_tricks.sliding_window_view(
                        ep_act, window_shape=horizon, axis=0
                    )
                    win = np.transpose(win, (0, 2, 1))[::stride].copy()

                chunks.append(win)
                suite_chunks += len(win)

        suite_counts[ds_dir.name] = suite_chunks

    all_raw = torch.from_numpy(np.concatenate(chunks, axis=0))  # [N, H, D]
    all_norm = normalizer.forward(all_raw)
    meta = {
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_chunks": int(all_norm.shape[0]),
        "suite_counts": suite_counts,
    }
    return all_norm, meta


def temporal_downsample_interp_rmse(a_cont: torch.Tensor, num_knots: int) -> float:
    """Baseline coarse representation: uniformly sample `num_knots` keyframes & linearly interpolate."""
    N, H, D_c = a_cont.shape
    if num_knots == 1:
        recon = a_cont.mean(dim=1, keepdim=True).expand_as(a_cont)
    else:
        # Pick evenly spaced indices in [0, H-1]
        idx = torch.linspace(0, H - 1, steps=num_knots).round().long()
        knots = a_cont[:, idx, :].transpose(1, 2)  # [N, D_c, num_knots]
        recon = F.interpolate(
            knots, size=H, mode="linear", align_corners=True
        ).transpose(1, 2)
    return float(torch.sqrt(((a_cont - recon) ** 2).mean()).item())


def dct_lowpass_rmse(decomposer: SpectralDecomposer, actions: torch.Tensor, m: int) -> float:
    a_cont = actions.index_select(-1, decomposer.cont_idx)
    c_m = decomposer.dct_mat[:m]
    f_c = torch.einsum("mh,nhd->nmd", c_m, a_cont)
    a_lp_cont = torch.einsum("mh,nmd->nhd", c_m, f_c)
    return float(torch.sqrt(((a_cont - a_lp_cont) ** 2).mean()).item())


def save_diagnostic_plot(
    out_png: Path,
    cum_all: np.ndarray,
    cum_trans: np.ndarray,
    cum_rot: np.ndarray,
    cum_per_dim: np.ndarray,
    dct_rmses: dict[int, float],
    td_rmses: dict[int, float],
    horizon: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = np.arange(1, horizon + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # Panel 1: Cumulative spectral energy rho(m)
    ax = axes[0]
    ax.plot(ms, cum_all * 100, "o-", linewidth=2.2, label="All continuous (0..5)", color="#185a4c")
    ax.plot(ms, cum_trans * 100, "s--", linewidth=1.8, label="Translation (x, y, z)", color="#1f6fb2")
    ax.plot(ms, cum_rot * 100, "^--", linewidth=1.8, label="Rotation (rx, ry, rz)", color="#c96b1f")
    ax.axhspan(70, 85, color="#e6efe3", alpha=0.6, label="Target band (70%-85%)")
    ax.set_xlabel("Low-frequency DCT cutoff m")
    ax.set_ylabel("Cumulative Spectral Energy ρ(m) [%]")
    ax.set_title(f"LIBERO Action Spectral Energy (H={horizon}, min/max norm)")
    ax.set_xlim(1, min(16, horizon))
    ax.set_ylim(0, 102)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=9)

    # Panel 2: Reconstruction RMSE DCT vs Temporal Downsampling
    ax2 = axes[1]
    k_list = sorted(dct_rmses.keys())
    ax2.plot(
        k_list,
        [dct_rmses[k] for k in k_list],
        "o-",
        linewidth=2.2,
        label="Orthonormal DCT-II (m coeffs)",
        color="#185a4c",
    )
    ax2.plot(
        k_list,
        [td_rmses[k] for k in k_list],
        "s--",
        linewidth=1.8,
        label="Temporal Downsample + Linear Interp (m knots)",
        color="#b54434",
    )
    ax2.set_xlabel("Coarse Token Budget m")
    ax2.set_ylabel("Continuous Action Recon RMSE (normalized [-1, 1])")
    ax2.set_title("Coarse Compression Efficiency: DCT vs. Temporal Keyframes")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline spectral diagnostics for SpecFlow-WAM")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home/ylu/world-model/SpecFlow-WAM/data/libero-lerobot-v3.0"),
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
    )
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--cont-idx", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--grip-idx", nargs="+", type=int, default=[6])
    parser.add_argument("--export-ms", nargs="+", type=int, default=[2, 3, 4, 6])
    parser.add_argument("--no-tail-padding", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/ylu/world-model/SpecFlow-WAM/data/spectral_stats"),
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("/home/ylu/world-model/SpecFlow-WAM/spectral_diagnostics_libero_H32.png"),
    )
    args = parser.parse_args()

    stats_json = args.data_root / "dataset_stats.json"
    normalizer = load_easywam_action_normalizer(stats_json, norm_mode="min/max")

    delta_mask = [i in args.cont_idx for i in range(args.action_dim)]
    dataset_dirs = [args.data_root / s for s in args.suites]

    print(f"Loading LIBERO parquet chunks (H={args.horizon}, tail_padding={not args.no_tail_padding})...")
    actions_norm, meta = load_normalized_action_chunks(
        dataset_dirs=dataset_dirs,
        normalizer=normalizer,
        horizon=args.horizon,
        delta_mask=delta_mask,
        include_tail_padding=not args.no_tail_padding,
    )
    print(
        f"Loaded {meta['total_episodes']} episodes, {meta['total_frames']} frames -> "
        f"{meta['total_chunks']} action chunks of shape {tuple(actions_norm.shape)}."
    )
    print(f"Per-suite chunk counts: {meta['suite_counts']}")

    # Inspect raw normalized action std per dim
    action_std = actions_norm.reshape(-1, args.action_dim).std(dim=0)
    action_mean = actions_norm.reshape(-1, args.action_dim).mean(dim=0)
    print("\nNormalized Action [-1, 1] Stats (per dim 0..6):")
    print("  mean:", [round(x, 4) for x in action_mean.tolist()])
    print("  std :", [round(x, 4) for x in action_std.tolist()])

    # Fit full spectrum using m=1 first to get full curves
    base_dec = SpectralDecomposer(
        horizon=args.horizon,
        action_dim=args.action_dim,
        cont_idx=args.cont_idx,
        grip_idx=args.grip_idx,
        num_low_freq=1,
    )
    res = base_dec.fit_stats(actions_norm)
    energy_u_d = res["energy_per_u_dim"]  # [H, D_c]
    cum_all = res["cum_energy_ratio"].numpy()
    cum_per_dim = res["cum_energy_per_dim"].numpy()

    e_trans = energy_u_d[:, :3].sum(dim=-1)
    e_rot = energy_u_d[:, 3:6].sum(dim=-1)
    cum_trans = (torch.cumsum(e_trans, dim=0) / e_trans.sum()).numpy()
    cum_rot = (torch.cumsum(e_rot, dim=0) / e_rot.sum()).numpy()

    # Compare DCT vs Temporal Downsample RMSE
    a_cont = actions_norm.index_select(-1, base_dec.cont_idx)
    check_ms = [m for m in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, args.horizon] if m <= args.horizon]
    dct_rmses = {m: dct_lowpass_rmse(base_dec, actions_norm, m) for m in check_ms}
    td_rmses = {m: temporal_downsample_interp_rmse(a_cont, m) for m in check_ms}

    print("\n=== Cumulative Spectral Energy ρ(m) & Recon RMSE (DCT vs Temporal Downsample) ===")
    header = (
        f"{'m':>3} | {'ρ_all%':>7} | {'ρ_xyz%':>7} | {'ρ_rpy%':>7} | "
        f"{'DCT RMSE':>8} | {'TD RMSE':>8} | {'DCT gain':>8} | Per-dim ρ(m)% [x,y,z,rx,ry,rz]"
    )
    print(header)
    print("-" * len(header))
    for m in check_ms:
        gain_pct = (td_rmses[m] - dct_rmses[m]) / max(td_rmses[m], 1e-8) * 100.0
        dim_str = ", ".join(f"{cum_per_dim[m - 1, d] * 100:4.1f}" for d in range(len(args.cont_idx)))
        print(
            f"{m:>3} | {cum_all[m - 1]*100:>6.2f}% | {cum_trans[m - 1]*100:>6.2f}% | "
            f"{cum_rot[m - 1]*100:>6.2f}% | {dct_rmses[m]:>8.4f} | {td_rmses[m]:>8.4f} | "
            f"{gain_pct:>+7.1f}% | [{dim_str}]"
        )

    # Export candidate m stats JSONs & print scale ratios
    print("\n=== Scale Normalization Stats (Coarse vs Fine) for Candidate m ===")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for m in args.export_ms:
        dec = SpectralDecomposer(
            horizon=args.horizon,
            action_dim=args.action_dim,
            cont_idx=args.cont_idx,
            grip_idx=args.grip_idx,
            num_low_freq=m,
        )
        m_res = dec.fit_stats(actions_norm)
        out_json = args.out_dir / f"libero_H{args.horizon}_m{m}.json"
        dec.save_stats(out_json)

        u0_std = dec.coarse_std[0].mean().item()
        u_last_std = dec.coarse_std[-1].mean().item()
        fine_cont_std = dec.fine_std[dec.cont_idx].mean().item()
        fine_grip_std = dec.fine_std[dec.grip_idx].mean().item()
        print(
            f"m={m} (ρ={m_res['rho_m']*100:.2f}%): "
            f"coarse_std[u=0]={u0_std:.4f}, coarse_std[u={m-1}]={u_last_std:.4f}, "
            f"fine_std(cont)={fine_cont_std:.4f}, fine_std(grip)={fine_grip_std:.4f}, "
            f"ratio(u0/fine_cont)={u0_std/fine_cont_std:.2f}x  -> saved {out_json}"
        )

    # Save diagnostic figure
    plot_ms = [m for m in range(1, min(17, args.horizon + 1))]
    dct_rmses_plot = {m: dct_lowpass_rmse(base_dec, actions_norm, m) for m in plot_ms}
    td_rmses_plot = {m: temporal_downsample_interp_rmse(a_cont, m) for m in plot_ms}
    save_diagnostic_plot(
        out_png=args.plot_path,
        cum_all=cum_all,
        cum_trans=cum_trans,
        cum_rot=cum_rot,
        cum_per_dim=cum_per_dim,
        dct_rmses=dct_rmses_plot,
        td_rmses=td_rmses_plot,
        horizon=args.horizon,
    )
    print(f"\nSaved diagnostic plot to: {args.plot_path}")


if __name__ == "__main__":
    main()
