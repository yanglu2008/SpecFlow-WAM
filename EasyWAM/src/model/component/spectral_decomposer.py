from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


class SpectralDecomposer(nn.Module):
    """Parameter-free orthonormal DCT-II / IDCT-II spectral decomposition & lifting.

    Separates continuous action channels (``cont_idx``) from discrete/binary gripper
    channels (``grip_idx``):
      - Coarse target: fixed lowest ``m`` DCT-II coefficients ``F_coarse`` of shape ``[B, m, D_c]``.
      - Analytic lift: zero-padded IDCT-II ``A_LP`` of shape ``[B, H, D]`` with 0 on ``grip_idx``.
      - Fine target: full-band time-domain residual ``delta_fine = A - A_LP`` of shape ``[B, H, D]``.
    """

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        cont_idx: Sequence[int],
        grip_idx: Sequence[int],
        num_low_freq: int,
    ) -> None:
        super().__init__()
        if not (1 <= num_low_freq <= horizon):
            raise ValueError(
                f"`num_low_freq` must be in [1, {horizon}], got {num_low_freq}."
            )
        cont_list = [int(i) for i in cont_idx]
        grip_list = [int(i) for i in grip_idx]
        if sorted(cont_list + grip_list) != list(range(action_dim)):
            raise ValueError(
                f"`cont_idx` ({cont_list}) + `grip_idx` ({grip_list}) must partition 0..{action_dim - 1}."
            )

        self.H = int(horizon)
        self.D = int(action_dim)
        self.m = int(num_low_freq)
        self.D_c = len(cont_list)
        self.D_g = len(grip_list)

        self.register_buffer(
            "cont_idx", torch.tensor(cont_list, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "grip_idx", torch.tensor(grip_list, dtype=torch.long), persistent=False
        )

        # Build orthonormal Type-II DCT matrix C of shape [H, H], satisfying C @ C.T == I_H
        n = torch.arange(self.H, dtype=torch.float64)
        u = torch.arange(self.H, dtype=torch.float64).unsqueeze(1)  # [H, 1]
        C = torch.cos(math.pi * (2.0 * n + 1.0) * u / (2.0 * self.H))
        scale = torch.full((self.H, 1), math.sqrt(2.0 / self.H), dtype=torch.float64)
        scale[0, 0] = math.sqrt(1.0 / self.H)
        C = (C * scale).to(torch.float32)

        self.register_buffer("dct_mat", C, persistent=False)  # [H, H]
        self.register_buffer("dct_low", C[: self.m], persistent=False)  # [m, H]

        # Scale normalization stats (populated via fit_stats() or load_stats())
        self.register_buffer("coarse_mean", torch.zeros(self.m, self.D_c))
        self.register_buffer("coarse_std", torch.ones(self.m, self.D_c))
        self.register_buffer("fine_std", torch.ones(self.D))

    def full_dct(self, action: torch.Tensor) -> torch.Tensor:
        """Compute full orthonormal DCT-II on continuous channels: [B, H, D] -> [B, H, D_c]."""
        a_cont = action.index_select(-1, self.cont_idx)
        return torch.einsum("uh,bhd->bud", self.dct_mat.to(action.dtype), a_cont)

    def decompose(
        self, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose normalized action chunk ``[B, H, D]`` into ``(f_coarse, a_lp, delta_fine)``."""
        if action.ndim != 3 or action.shape[1] != self.H or action.shape[2] != self.D:
            raise ValueError(
                f"Expected action shape [B, {self.H}, {self.D}], got {tuple(action.shape)}."
            )
        a_cont = action.index_select(-1, self.cont_idx)  # [B, H, D_c]
        f_coarse = torch.einsum("mh,bhd->bmd", self.dct_low.to(action.dtype), a_cont)
        a_lp = self.lift(f_coarse)
        delta_fine = action - a_lp
        return f_coarse, a_lp, delta_fine

    def lift(self, f_coarse: torch.Tensor) -> torch.Tensor:
        """Analytic zero-padded IDCT-II lift: [B, m, D_c] -> [B, H, D] (0 on grip_idx)."""
        if (
            f_coarse.ndim != 3
            or f_coarse.shape[1] != self.m
            or f_coarse.shape[2] != self.D_c
        ):
            raise ValueError(
                f"Expected f_coarse shape [B, {self.m}, {self.D_c}], got {tuple(f_coarse.shape)}."
            )
        B = f_coarse.shape[0]
        a_lp_cont = torch.einsum("mh,bmd->bhd", self.dct_low.to(f_coarse.dtype), f_coarse)
        a_lp = torch.zeros(B, self.H, self.D, device=f_coarse.device, dtype=f_coarse.dtype)
        a_lp.index_copy_(-1, self.cont_idx, a_lp_cont)
        return a_lp

    def norm_coarse(self, f_coarse: torch.Tensor) -> torch.Tensor:
        return (
            f_coarse - self.coarse_mean.to(device=f_coarse.device, dtype=f_coarse.dtype)
        ) / self.coarse_std.to(device=f_coarse.device, dtype=f_coarse.dtype)

    def denorm_coarse(self, f_coarse_norm: torch.Tensor) -> torch.Tensor:
        return (
            f_coarse_norm
            * self.coarse_std.to(device=f_coarse_norm.device, dtype=f_coarse_norm.dtype)
            + self.coarse_mean.to(device=f_coarse_norm.device, dtype=f_coarse_norm.dtype)
        )

    def norm_fine(self, delta_fine: torch.Tensor) -> torch.Tensor:
        return delta_fine / self.fine_std.to(
            device=delta_fine.device, dtype=delta_fine.dtype
        )

    def denorm_fine(self, delta_fine_norm: torch.Tensor) -> torch.Tensor:
        return delta_fine_norm * self.fine_std.to(
            device=delta_fine_norm.device, dtype=delta_fine_norm.dtype
        )

    def reconstruct(
        self, f_coarse_norm: torch.Tensor, delta_fine_norm: torch.Tensor
    ) -> torch.Tensor:
        f_coarse = self.denorm_coarse(f_coarse_norm)
        a_lp = self.lift(f_coarse)
        delta_fine = self.denorm_fine(delta_fine_norm)
        return a_lp + delta_fine

    @torch.no_grad()
    def fit_stats(self, actions_all: torch.Tensor, eps: float = 1e-4) -> Dict[str, Any]:
        """Compute scale stats and full/per-dim cumulative spectral energy curves on [N, H, D]."""
        actions_f32 = actions_all.to(dtype=torch.float32, device=self.dct_mat.device)
        f_coarse, _, delta_fine = self.decompose(actions_f32)

        self.coarse_mean.copy_(f_coarse.mean(dim=0))
        self.coarse_std.copy_(f_coarse.std(dim=0).clamp(min=eps))
        self.fine_std.copy_(delta_fine.reshape(-1, self.D).std(dim=0).clamp(min=eps))

        f_full = self.full_dct(actions_f32)  # [N, H, D_c]
        energy_u_d = (f_full ** 2).mean(dim=0)  # [H, D_c]
        energy_u = energy_u_d.sum(dim=-1)  # [H]

        cum_energy_ratio = torch.cumsum(energy_u, dim=0) / energy_u.sum().clamp(min=1e-12)
        cum_energy_per_dim = torch.cumsum(energy_u_d, dim=0) / energy_u_d.sum(
            dim=0, keepdim=True
        ).clamp(min=1e-12)

        return {
            "num_chunks": int(actions_f32.shape[0]),
            "energy_per_u": energy_u,
            "energy_per_u_dim": energy_u_d,
            "cum_energy_ratio": cum_energy_ratio,
            "cum_energy_per_dim": cum_energy_per_dim,
            "rho_m": float(cum_energy_ratio[self.m - 1].item()),
        }

    def export_stats(self) -> Dict[str, Any]:
        return {
            "horizon": self.H,
            "action_dim": self.D,
            "cont_idx": self.cont_idx.tolist(),
            "grip_idx": self.grip_idx.tolist(),
            "num_low_freq": self.m,
            "coarse_mean": self.coarse_mean.detach().cpu().tolist(),
            "coarse_std": self.coarse_std.detach().cpu().tolist(),
            "fine_std": self.fine_std.detach().cpu().tolist(),
        }

    def save_stats(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.export_stats(), f, indent=2)

    def load_stats(self, path: str | Path) -> None:
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if int(payload["horizon"]) != self.H or int(payload["num_low_freq"]) != self.m:
            raise ValueError(
                f"Stats mismatch: file has (H={payload['horizon']}, m={payload['num_low_freq']}), "
                f"expected (H={self.H}, m={self.m})."
            )
        if payload["cont_idx"] != self.cont_idx.tolist() or payload["grip_idx"] != self.grip_idx.tolist():
            raise ValueError("Stats cont_idx/grip_idx mismatch with SpectralDecomposer.")
        self.coarse_mean.copy_(torch.tensor(payload["coarse_mean"], dtype=self.coarse_mean.dtype))
        self.coarse_std.copy_(torch.tensor(payload["coarse_std"], dtype=self.coarse_std.dtype))
        self.fine_std.copy_(torch.tensor(payload["fine_std"], dtype=self.fine_std.dtype))
