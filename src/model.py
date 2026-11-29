# R3-optimized model: strict four pseudo-well Student-t supervision + adjacent interfaces + full convolution.
# Revision adds time-index feature (no label leakage), stable seismic normalization, and less aggressive
# physics/lateral penalties while keeping original gated-mean head. All metrics must be regenerated.
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
advanced_bnn_with_physics_integrated.py
- Physics-Informed BNN + Well constraints
- Auto well mapping (无需命令行调 B/C)、分层划分、井样本强制进入每批
- Physics loss 做标准化，尺度更稳
- 训练/验证可视化+预测可视化齐全（含角度道 原始 vs 合成）
"""

import os, json, math, random
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path
from scipy import stats as _stats
from itertools import chain
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split, Subset, Sampler
import numpy as np, torch, torch.nn.functional as F
from numpy.fft import rfft
from scipy.stats import norm
plt.rcParams["figure.dpi"] = 120
# === ADD: imports (放在其他 import 之后均可) ===
import torch.nn.functional as F
from numpy.fft import rfft, rfftfreq

EPS = 1e-6

# Runtime covariance setting: "full" for the proposed model or "diagonal" for R1-1 ablation.
COVARIANCE_MODE = "full"

# ---------------- bayesian-torch optional ----------------
try:
    from bayesian_torch.layers import LinearReparameterization, LinearFlipout
    _HAS_BAYES = True
except Exception:
    LinearReparameterization = None
    LinearFlipout = None
    _HAS_BAYES = False


# ====================== Physics ======================
class AkiRichardsRickerPhysics(nn.Module):
    """Sequence-based elastic forward model: adjacent-interface Aki-Richards + Ricker convolution.

    Input : elastic properties [B, T, 3] in physical units (Vp m/s, Vs m/s, RHOB g/cc)
    Output: synthetic angle gathers [B, T, A]

    The full reflectivity sequence is convolved with a centered Ricker wavelet.
    The loss is evaluated only at samples with complete wavelet support inside
    the prediction window, avoiding zero-padding edge contamination.
    """
    def __init__(self, angle_degs, dominant_freq=35.0, dt=0.001,
                 wavelet_len=81, smooth_sigma=3.0, wavelet_phase_deg=0.0):
        super().__init__()
        angle_degs = torch.as_tensor(angle_degs, dtype=torch.float32).reshape(-1)
        if angle_degs.numel() < 1:
            raise ValueError("angle_degs must contain at least one angle")
        if torch.any(angle_degs.abs() >= 60):
            raise ValueError("Aki-Richards approximation expects moderate incidence angles (<60 deg)")
        self.register_buffer("angle_degs", angle_degs)
        self.dominant_freq = float(dominant_freq)
        self.dt = float(dt)
        self.wavelet_len = int(wavelet_len)
        self.smooth_sigma = float(smooth_sigma)
        self.wavelet_phase_deg = float(wavelet_phase_deg)
        if self.dominant_freq <= 0 or self.dt <= 0:
            raise ValueError("dominant_freq and dt must be positive")
        if self.wavelet_len < 3:
            raise ValueError("wavelet_len must be >= 3")
        # Per-angle amplitude calibration is necessary because processed angle stacks
        # may have different gains. It is bounded and regularized around unity.
        self.log_gain = nn.Parameter(torch.zeros(angle_degs.numel(), dtype=torch.float32))

    def _ricker(self, length, device, dtype):
        length = int(length)
        if length % 2 == 0:
            length -= 1
        t = (torch.arange(length, device=device, dtype=dtype) - length // 2) * self.dt
        x = torch.pi * self.dominant_freq * t
        w = (1.0 - 2.0 * x.square()) * torch.exp(-x.square())
        # Optional constant-phase rotation. Zero degrees reproduces the zero-phase
        # Ricker used by the nominal Marmousi2 forward model.
        if abs(self.wavelet_phase_deg) > 1e-8:
            spec = torch.fft.rfft(w)
            phase = math.radians(self.wavelet_phase_deg)
            rot = torch.ones_like(spec)
            if spec.numel() > 1:
                rot[1:] = torch.exp(
                    torch.complex(
                        torch.zeros_like(spec.real[1:]),
                        torch.full_like(spec.real[1:], -phase)
                    )
                )
            w = torch.fft.irfft(spec * rot, n=length)
        # Preserve peak amplitude; do not silently energy-normalize the wavelet.
        w = w / w.abs().max().clamp_min(1e-8)
        return w

    @staticmethod
    def aki_richards_interfaces(props):
        """Calculate PP reflection coefficients at interfaces between adjacent samples."""
        if props.ndim != 3 or props.shape[-1] < 3:
            raise ValueError(f"props must be [B,T,3], got {tuple(props.shape)}")
        vp = props[..., 0].clamp_min(1e-6)
        vs = props[..., 1].clamp_min(1e-6)
        rho = props[..., 2].clamp_min(1e-6)

        vp1, vp2 = vp[:, :-1], vp[:, 1:]
        vs1, vs2 = vs[:, :-1], vs[:, 1:]
        ro1, ro2 = rho[:, :-1], rho[:, 1:]

        vp_avg = (vp1 + vp2).clamp_min(1e-6) * 0.5
        vs_avg = (vs1 + vs2).clamp_min(1e-6) * 0.5
        ro_avg = (ro1 + ro2).clamp_min(1e-6) * 0.5

        # Relative contrasts are calculated from adjacent samples (upper -> lower),
        # normalized by arithmetic interface averages. This is the same convention
        # used by Eq. (17): dVp/Vp, dVs/Vs and dRho/Rho.
        dvp = (vp2 - vp1) / vp_avg
        dvs = (vs2 - vs1) / vs_avg
        dro = (ro2 - ro1) / ro_avg
        return dvp, dvs, dro, vs_avg / vp_avg

    def forward(self, props_denorm):
        if props_denorm.ndim != 3 or props_denorm.shape[-1] < 3:
            raise ValueError(
                "AkiRichardsRickerPhysics expects [B,T,3] elastic sequences; "
                f"received {tuple(props_denorm.shape)}"
            )
        B, T, _ = props_denorm.shape
        if T < 2:
            return props_denorm.new_zeros((B, T, self.angle_degs.numel()))

        dvp, dvs, dro, vs_vp = self.aki_richards_interfaces(props_denorm[..., :3])
        theta = self.angle_degs.to(device=props_denorm.device, dtype=props_denorm.dtype)
        theta = theta * (torch.pi / 180.0)
        sin2 = torch.sin(theta).square().view(1, 1, -1)
        tan2 = torch.tan(theta).square().view(1, 1, -1)

        dvp = dvp.unsqueeze(-1)
        dvs = dvs.unsqueeze(-1)
        dro = dro.unsqueeze(-1)
        vs_vp2 = vs_vp.square().unsqueeze(-1)

        # Three-term Aki-Richards PP approximation (Eq. 17):
        # Rpp(theta) = A + B sin^2(theta) + C[tan^2(theta)-sin^2(theta)].
        A0 = 0.5 * (dvp + dro)
        B0 = 0.5 * dvp - 2.0 * vs_vp2 * (2.0 * dvs + dro)
        C0 = 0.5 * dvp
        r_interface = A0 + B0 * sin2 + C0 * (tan2 - sin2)  # [B,T-1,A]

        # Place interface reflectivity at the lower sample index; top sample is zero.
        reflectivity = torch.cat(
            [props_denorm.new_zeros((B, 1, r_interface.shape[-1])), r_interface], dim=1
        )

        # Convolve each angle independently with the same dominant-frequency Ricker wavelet.
        k = min(self.wavelet_len, T if T % 2 == 1 else T - 1)
        k = max(3, k)
        wavelet = self._ricker(k, props_denorm.device, props_denorm.dtype)
        # torch.nn.functional.conv1d computes cross-correlation. Flip the kernel
        # so this operation is the mathematical convolution R * w, including
        # non-zero constant-phase wavelets. For zero-phase Ricker, the result is
        # unchanged because the wavelet is symmetric.
        wavelet_conv = torch.flip(wavelet, dims=[0])
        weight = wavelet_conv.view(1, 1, k).expand(r_interface.shape[-1], 1, k).contiguous()
        rec = F.conv1d(
            reflectivity.transpose(1, 2), weight,
            padding=k // 2, groups=r_interface.shape[-1]
        ).transpose(1, 2)

        gain = torch.exp(torch.clamp(self.log_gain, min=-2.0, max=2.0))
        rec = rec * gain.view(1, 1, -1)
        return rec

    def gain_regularization(self):
        return self.log_gain.square().mean()

    def bandlimit_props(self, props_denorm):
        """Positive Gaussian low-pass smoothing; unlike a Ricker wavelet it preserves DC."""
        if props_denorm.ndim != 3 or props_denorm.shape[-1] < 3:
            raise ValueError(f"bandlimit_props expects [B,T,3], got {tuple(props_denorm.shape)}")
        B, T, C = props_denorm.shape
        if T < 3:
            return props_denorm
        sigma = max(0.5, float(self.smooth_sigma))
        radius = min(int(math.ceil(3.0 * sigma)), (T - 1) // 2)
        if radius < 1:
            return props_denorm
        x = torch.arange(-radius, radius + 1, device=props_denorm.device, dtype=props_denorm.dtype)
        kernel = torch.exp(-0.5 * (x / sigma).square())
        kernel = kernel / kernel.sum().clamp_min(1e-12)
        weight = kernel.view(1, 1, -1).expand(C, 1, -1).contiguous()
        z = props_denorm.transpose(1, 2)
        z = F.pad(z, (radius, radius), mode="replicate")
        z = F.conv1d(z, weight, groups=C)
        return z.transpose(1, 2).contiguous()

def calibrate_training_well_physics(physics_model, mod, stack, locations,
                                    props_idx=(0, 1, 2), angles_idx=(0, 1, 2)):
    """Initialize existing gain parameters, using *only* supplied training logs.

    Bounds encompass the observed training ranges with fixed margins. This does
    not constrain predictions by clipping or alter the network/likelihood.
    """
    import numpy as np
    import torch
    locations = sorted(set(tuple(map(int, lt)) for lt in locations))
    if not locations:
        raise ValueError("Physics calibration requires visible training wells")
    props = np.stack([np.asarray(mod[l, t])[list(props_idx)].T for l, t in locations])
    observed = np.stack([np.asarray(stack[l, t])[list(angles_idx)].T for l, t in locations])
    if not np.isfinite(props).all() or not np.isfinite(observed).all() or (props <= 0).any():
        raise ValueError("Invalid training-well logs or seismic in physics calibration")
    parameter = physics_model.log_gain
    # Divide out any existing gain to make this operation idempotent.
    with torch.no_grad():
        z = torch.as_tensor(props, device=parameter.device, dtype=parameter.dtype)
        forward = physics_model(z) / parameter.clamp(-2, 2).exp().view(1, 1, -1)
        predicted = forward.detach().cpu().double().numpy()
    pad = int(physics_model.wavelet_len) // 2 + 1
    if props.shape[1] <= 2 * pad:
        raise ValueError("Training logs too short for wavelet support")
    a = predicted[:, pad:-pad].reshape(-1, predicted.shape[-1])
    b = observed[:, pad:-pad].reshape(-1, observed.shape[-1]).astype(np.float64)
    gains = np.sum(a*b, axis=0) / np.maximum(np.sum(a*a, axis=0), 1e-20)
    correlations = [float(np.corrcoef(a[:, j], b[:, j])[0, 1]) for j in range(a.shape[1])]
    if (not np.isfinite(gains).all() or (gains <= np.exp(-2)).any()
            or (gains >= np.exp(2)).any() or min(correlations) < 0.9):
        raise ValueError(f"Training-well physics mismatch: gains={gains}, correlations={correlations}")
    with torch.no_grad():
        parameter.copy_(torch.as_tensor(np.log(gains), device=parameter.device, dtype=parameter.dtype))
    ratio = props[..., 1] / props[..., 0]
    return dict(fit_locations=[list(lt) for lt in locations], angle_gains=gains.tolist(),
                forward_correlations=correlations,
                relative_forward_rmse=(np.sqrt(np.mean((a*gains-b)**2, axis=0)) /
                                       np.maximum(b.std(axis=0), 1e-12)).tolist(),
                vs_vp_bounds=[max(0.01, float(ratio.min())-0.02), min(0.95, float(ratio.max())+0.02)],
                rho_min=max(0.1, float(props[..., 2].min())-0.02),
                external_labels_used=False)


class PhysicsInformedLossLearnable:
    def __init__(self, physics_model, physics_weight=0.1, data_weight=1.0,
                 x_mean=None, x_std=None, standardize=True, prior_weight: float = 0.05,
                 avo_weight: float = 1.0,
                 # === 岩石物理先验相关参数 ===
                 rp_weight: float = 0.05,
                 vp_vs_bounds=(0.4, 0.7),   # Vs/Vp 合理区间（可按你工区再调）
                 rho_min: float = 1.9):     # 密度下限（g/cc，大致值）

        self.physics_model = physics_model          # 可学习正演核
        self.physics_weight = float(physics_weight) # 地震域物理一致性权重（raw）
        self.data_weight = float(data_weight)       # 这里只做记录
        self.prior_weight = float(prior_weight)     # 低频趋势项相对权重
        self.avo_weight = float(avo_weight)         # AVO 数据域约束相对权重

        # 岩石物理先验
        self.rp_weight = float(rp_weight)           # 岩石物理先验 raw 权重
        self.vp_vs_bounds = tuple(vp_vs_bounds)
        self.rho_min = float(rho_min)

        self.mse = torch.nn.MSELoss()

        # 还原地震振幅用的均值 / 方差
        self.x_mean = None if x_mean is None else torch.as_tensor(x_mean, dtype=torch.float32)
        self.x_std  = None if x_std  is None else torch.as_tensor(x_std,  dtype=torch.float32)
        self.standardize = bool(standardize)

        self._debug_printed_once = False   # 控制 debug 打印频率

    # --------- 岩石物理先验：Vs/Vp & RHOB 下限 ----------

    def _rock_physics_prior(self, props_denorm: torch.Tensor) -> torch.Tensor:
        """
        简单岩石物理先验（带尺度控制）：
        - Vs/Vp 比例应在 [low, high] 之间（超出范围按“偏离比例”惩罚）
        - 密度 RHOB 不应太小 (>= rho_min)，用相对偏差惩罚
        返回值控制在 ~[0, 10] 左右，避免爆炸。
        """
        import torch
        import torch.nn.functional as F

        Vp  = props_denorm[..., 0]
        Vs  = props_denorm[..., 1]
        Rho = props_denorm[..., 2]

        # 1) Vs/Vp 比（无量纲）
        ratio = Vs / Vp.clamp_min(1e-6)
        low, high = self.vp_vs_bounds
        low  = float(low)
        high = float(high)

        # 超出区间的偏离量，按区间宽度归一化
        width = max(high - low, 1e-3)
        under = F.relu(low  - ratio) / width     # ratio < low
        over  = F.relu(ratio - high) / width     # ratio > high
        penalty_ratio = under + over             # >=0，一般不会太大

        # 2) 密度下限（用相对偏差）
        #   drho = (rho_min - Rho)/rho_min，低于 rho_min 的地方 drho>0
        rel_deficit = (self.rho_min - Rho) / max(self.rho_min, 1e-3)
        penalty_rho = F.relu(rel_deficit)        # 一般在 [0,1] 之间

        # 3) 组合 & 限幅
        rp = penalty_ratio + 0.5 * penalty_rho   # 每点 penalty
        rp = rp.mean()                           # 对 batch 取均值
        rp = torch.clamp(rp, 0.0, 10.0)          # 最多 10，防止极端 batch
        return rp


    # ------------------- 主调用 -------------------

    def __call__(self, pred, target, kl_divergence, seismic_input, denormalize_fn=None,
                 lowfreq_target=None, well_mask=None):
        import torch
        import torch.nn.functional as F

        device = pred.device

        # pred / target: (B, win, 3)
        if pred.dim() != 3 or pred.size(-1) < 3:
            raise RuntimeError(f"[PHYS] pred must be (B,win,3), got {tuple(pred.shape)}")
        if (target is not None) and (target.dim() != 3 or target.size(-1) < 3):
            raise RuntimeError(f"[PHYS] target must be (B,win,3), got {tuple(target.shape)}")

        B, W, C = pred.shape

        # ---- 0) 监督标签仅在训练伪井位置有效 ----
        if well_mask is None:
            well_mask_t = torch.ones((B,), dtype=torch.bool, device=device)
        else:
            well_mask_t = torch.as_tensor(well_mask, dtype=torch.bool, device=device).reshape(-1)
            if well_mask_t.numel() != B:
                raise ValueError(f"well_mask length {well_mask_t.numel()} != batch size {B}")
        if target is not None and bool(well_mask_t.any()):
            data_loss = self.mse(pred[well_mask_t], target[well_mask_t])
        else:
            data_loss = torch.zeros((), device=device)

        # ---- 1) 反归一化预测弹性参数；不读取非井位置的真实弹性标签 ----
        if denormalize_fn is not None:
            props_pred = denormalize_fn(pred).clone()  # (B,win,3)
        else:
            props_pred = pred

        # ---- 2) 用相邻界面反射系数 + Ricker 卷积进行物理正演 ----
        synth = self.physics_model(props_pred).clone()  # [B,W,A] in physical seismic-amplitude units
        if synth.dim() != 3:
            raise RuntimeError(f"[PHYS] synth must be (B,win,A), got {tuple(synth.shape)}")
        A = int(synth.shape[-1])

        # ---- 3) 从输入地震中提取中心 line（X 已按 train-only X_mean/X_std 标准化）----
        if seismic_input.dim() == 4:
            A_in = int(seismic_input.shape[1])
            hl = int(seismic_input.shape[2] // 2)
            # add_line_diff=True 时前 A 个通道才是原始角度数据，后 A 个是差分特征。
            center_aw = seismic_input[:, :min(A, A_in), hl, :].contiguous()
            center_norm = center_aw.transpose(1, 2).contiguous()  # [B,W,A]
        elif seismic_input.dim() == 3:
            A_in = int(seismic_input.shape[1])
            center_norm = seismic_input[:, :min(A, A_in), :].transpose(1, 2).contiguous()
        elif seismic_input.dim() == 2:
            if seismic_input.shape[1] % A != 0:
                raise RuntimeError(
                    f"[PHYS] cannot reshape seismic_input flat dim={seismic_input.shape[1]} with A={A}"
                )
            K = int(seismic_input.shape[1] // A)
            center_norm = seismic_input.view(B, A, K).transpose(1, 2).contiguous()
        else:
            raise RuntimeError(f"[PHYS] unexpected seismic_input.dim={seismic_input.dim()}")

        A_use = min(int(center_norm.shape[-1]), int(synth.shape[-1]))
        W_use = min(int(center_norm.shape[1]), int(synth.shape[1]), int(W))
        center_norm = center_norm[:, :W_use, :A_use]
        synth = synth[:, :W_use, :A_use]

        # ---- 3) 使用与数据集完全相同的 train-only 统计量标准化正演结果 ----
        # center_norm 本身已经是 (raw - X_mean) / X_std，不能再用当前 batch
        # 的均值/方差二次标准化，否则会掩盖正演振幅误差。
        if self.standardize and (self.x_mean is not None) and (self.x_std is not None):
            xm = self.x_mean.to(device=device, dtype=synth.dtype)
            xs = self.x_std.to(device=device, dtype=synth.dtype).clamp_min(1e-6)
            if xm.dim() == 2 and xs.dim() == 2:
                A_stat = min(int(xm.shape[0]), int(xs.shape[0]), A_use)
                W_stat = min(int(xm.shape[1]), int(xs.shape[1]), W_use)
                mu = xm[:A_stat, :W_stat].transpose(0, 1).unsqueeze(0)
                sd = xs[:A_stat, :W_stat].transpose(0, 1).unsqueeze(0)
                center_std = center_norm[:, :W_stat, :A_stat]
                synth_std = (synth[:, :W_stat, :A_stat] - mu) / sd
            elif xm.dim() == 1 and xs.dim() == 1:
                A_stat = min(int(xm.numel()), int(xs.numel()), A_use)
                mu = xm[:A_stat].view(1, 1, -1)
                sd = xs[:A_stat].clamp_min(1e-6).view(1, 1, -1)
                center_std = center_norm[:, :, :A_stat]
                synth_std = (synth[:, :, :A_stat] - mu) / sd
            else:
                raise RuntimeError(
                    f"[PHYS] unexpected x_mean/x_std shape: xm={tuple(xm.shape)}, xs={tuple(xs.shape)}"
                )
        else:
            center_std = center_norm
            synth_std = synth

        # Robustly limit extreme amplitudes while retaining the same normalization.
        sat = 5.0
        center_std = sat * torch.tanh(center_std / sat)
        synth_std = sat * torch.tanh(synth_std / sat)

        # Complete reflectivity-wavelet convolution is reliable only where the full
        # wavelet support lies inside the predicted sequence. Exclude zero-padded edges.
        wavelet_len = int(getattr(self.physics_model, "wavelet_len", 1))
        half_wavelet = wavelet_len // 2
        if W_use <= 2 * half_wavelet:
            raise RuntimeError(
                f"Physics window W={W_use} must exceed wavelet support {wavelet_len}; "
                "increase --win or shorten --physics_wavelet_len."
            )
        valid = slice(half_wavelet, W_use - half_wavelet)
        physics_misfit_raw = F.smooth_l1_loss(
            synth_std[:, valid, :], center_std[:, valid, :],
            reduction="mean", beta=1.0
        )
        physics_misfit = physics_misfit_raw

        # ---- 5) 低频趋势约束 ----
        # lowfreq_target is generated by Gaussian low-pass filtering each well log
        # along the full trace before window extraction. Only training-well rows enter this term.
        prior_loss = torch.zeros((), device=device)
        if lowfreq_target is not None and bool(well_mask_t.any()):
            if lowfreq_target.shape != pred.shape:
                raise ValueError(
                    f"lowfreq_target shape {tuple(lowfreq_target.shape)} != pred shape {tuple(pred.shape)}"
                )
            prior_loss = F.smooth_l1_loss(
                pred[well_mask_t], lowfreq_target[well_mask_t],
                reduction="mean", beta=0.5
            )

        # ---- 6) 岩石物理先验 ----
        rp_raw = torch.zeros((), device=device)
        if self.rp_weight > 0.0:
            rp_raw = self._rock_physics_prior(props_pred)  # 已支持 [...,3]
            rp_raw = torch.clamp(rp_raw, 0.0, 10.0)

        # Weakly regularize the per-angle gain around unity; avoid using a free bias
        # that could absorb systematic errors and weaken the physical constraint.
        gain_reg = torch.zeros((), device=device)
        if hasattr(self.physics_model, "gain_regularization"):
            gain_reg = self.physics_model.gain_regularization()

        # Fallback is already multiplied by the outer physics weight. In the normal
        # training path the caller combines separately normalized AVO/LF terms.
        physics_loss = float(self.physics_weight) * (
            float(self.avo_weight) * physics_misfit
            + float(self.prior_weight) * prior_loss
            + float(self.rp_weight) * rp_raw
            + 1e-3 * gain_reg
        )
        physics_loss = torch.nan_to_num(physics_loss, nan=0.0, posinf=0.0, neginf=0.0)

        if (not self._debug_printed_once) or (torch.rand(()) < 0.001):
            print(
                f"[PHYS DEBUG] misfit_raw={physics_misfit_raw.item():.3e}, "
                f"prior={prior_loss.item():.3e}, rp_raw={rp_raw.item():.3e}, gain_reg={gain_reg.item():.3e}, "
                f"physics_loss(fallback, no w_phys)={physics_loss.item():.3e}, "
                f"phys_w(outside)={float(self.physics_weight):.3e}, "
                f"avo_w(rel)={float(self.avo_weight):.3e}, lf_w(rel)={float(self.prior_weight):.3e}, "
                f"rp_w(rel)={float(self.rp_weight):.3e}"
            )
            self._debug_printed_once = True

        return {
            "physics_loss": physics_loss,
            "physics_misfit": physics_misfit,
            "prior_loss": prior_loss,
            "rock_prior": rp_raw,
            "gain_regularization": gain_reg,
        }


# ====================== Utils ======================
import numpy as np

def _as_np_idx(idx):
    if idx is None:
        return np.array([], dtype=np.int64)
    if hasattr(idx, "cpu"):  # torch tensor
        idx = idx.cpu().numpy()
    return np.asarray(idx, dtype=np.int64).reshape(-1)

def check_split_leakage(ds, train_indices, val_indices, *, line_ctx=1, loow_lt_set=None, verbose=1):
    """
    检查两类泄漏：
      1) (l,t) 是否同时出现在 train / val（window 随机切最常见）
      2) 2.5D 邻域泄漏：line_ctx>1 时，train 是否落入 val 的同 trace 线向邻域带（会让 patch“看到”val附近信息）
    """
    train_indices = _as_np_idx(train_indices)
    val_indices   = _as_np_idx(val_indices)

    samples = np.asarray(ds.samples).astype(int)  # [N,3] = (l,t,tau)
    lt_train = samples[train_indices, :2]
    lt_val   = samples[val_indices,   :2]

    # --- 1) (l,t) group overlap ---
    train_lt_set = set(map(tuple, lt_train.tolist()))
    val_lt_set   = set(map(tuple, lt_val.tolist()))
    overlap = train_lt_set.intersection(val_lt_set)

    if verbose:
        print(f"[LEAK-CHECK] train_idx={len(train_indices)} val_idx={len(val_indices)}")
        print(f"[LEAK-CHECK] unique (l,t): train={len(train_lt_set)} val={len(val_lt_set)} overlap={len(overlap)}")

    if len(overlap) > 0:
        ex = list(overlap)[:10]
        raise RuntimeError(f"[LEAK][(l,t)-OVERLAP] train/val share same (l,t)! examples={ex}")

    # --- 2) LOOW: val 必须只包含 loow_lt_set（如果提供）---
    if loow_lt_set is not None and len(loow_lt_set) > 0:
        bad = [tuple(x) for x in lt_val.tolist() if tuple(x) not in loow_lt_set]
        if len(bad) > 0:
            raise RuntimeError(f"[LEAK][LOOW-VAL-NONLOOW] val contains non-loow (l,t)! examples={bad[:10]}")
        if verbose:
            print(f"[LEAK-CHECK][LOOW] val (l,t) all in loow_lt_set size={len(loow_lt_set)}")

    # --- 3) 2.5D 邻域泄漏防护检查 ---
    hl = int(line_ctx) // 2
    if hl > 0:
        band = hl  # actual 2.5-D receptive half-width; line_ctx=11 -> exclude +/-5 lines
        lt_train_arr = lt_train.astype(int)

        # 需要一个“目标集合”：优先用 loow_lt_set，否则用 val_lt_set（通用）
        target = loow_lt_set if (loow_lt_set is not None and len(loow_lt_set) > 0) else val_lt_set

        bad2 = []
        for (lw, tw) in target:
            lw = int(lw); tw = int(tw)
            hit = np.where((lt_train_arr[:, 1] == tw) & (np.abs(lt_train_arr[:, 0] - lw) <= band))[0]
            if hit.size > 0:
                bad2.append((lw, tw, int(hit.size)))
        if len(bad2) > 0:
            raise RuntimeError(f"[LEAK][2.5D-NEIGHBOR] train has samples within ±{band} lines on same trace of VAL/LOOW! "
                               f"examples={bad2[:10]} (line_ctx={line_ctx})")

        if verbose:
            print(f"[LEAK-CHECK][2.5D] OK: no neighbor overlap within ±{band} lines on same trace (line_ctx={line_ctx}).")

    print("[LEAK-CHECK] ✅ PASS")


def check_mod_channel_health(ds, indices, name="SET", props_idx=(0,1,2)):
    """
    检查标签通道是否退化（RHOB 常数/近似全零/方差极小）。
    """
    idx = _as_np_idx(indices)
    samples = np.asarray(ds.samples).astype(int)
    l = samples[idx, 0]; t = samples[idx, 1]; tau = samples[idx, 2]

    # 取标签
    Y = ds.mod[l, t, : , tau]  # [M,C]
    # 只关心 props_idx
    Yp = Y[:, list(props_idx)].astype(np.float64)  # [M,3]
    mean = Yp.mean(axis=0)
    std  = Yp.std(axis=0)
    vmin = Yp.min(axis=0)
    vmax = Yp.max(axis=0)

    print(f"[Y-HEALTH][{name}] M={len(idx)}")
    for i, nm in enumerate(["VP","VS","RHOB"]):
        print(f"  - {nm}: mean={mean[i]:.6g} std={std[i]:.6g} min={vmin[i]:.6g} max={vmax[i]:.6g}")

    # RHOB 红线：std 非常小
    if std[2] < 1e-6:
        print(f"[Y-HEALTH][{name}][WARN] RHOB std too small ({std[2]:.3e}). "
              f"大概率：第三通道常数/全零/单位或读取错误。")
    return mean, std







def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def pick_big_numeric(d: dict):
    best_key, best_arr, best_score = None, None, -1
    for k, v in d.items():
        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number):
            score = int(np.prod(v.shape))
            if score > best_score:
                best_key, best_arr, best_score = k, v, score
    if best_arr is None:
        raise ValueError(".mat 里没有找到数值数组")
    return best_key, best_arr

def load_4d(path: str):
    d = sio.loadmat(path)
    key, arr = pick_big_numeric(d)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 4: raise ValueError(f"{path} 主数组不是 4D，得到 {arr.shape}")
    print(f"{os.path.basename(path)}: key='{key}', shape={arr.shape}, dtype={arr.dtype}")
    return arr, key

def quick_stats(name, arr):
    arr = np.asarray(arr)
    print(f"[CHECK] {name:<12s} shape={arr.shape}  min={arr.min():.6g}  max={arr.max():.6g}  mean={arr.mean():.6g}  std={arr.std():.6g}")

def load_wells_xlsx(path, base=1, swap_lt=True):
    import pandas as pd
    T = pd.read_excel(path, header=None, engine='openpyxl')
    if T.shape[1] < 3:
        raise ValueError("井位表至少三列：井名/线号/道号")
    lines = pd.to_numeric(T.iloc[:,1], errors="coerce").values
    traces= pd.to_numeric(T.iloc[:,2], errors="coerce").values
    if swap_lt: lines, traces = traces, lines
    wells = np.stack([lines - base, traces - base], axis=1).astype(float)
    mask = np.isfinite(wells).all(axis=1)
    wells = wells[mask].astype(int)
    wells = wells[(wells[:,0] >= 0) & (wells[:,1] >= 0)]
    print(f"[INFO] Loaded {len(wells)} wells (base={base}, swap_lt={swap_lt}) from {path}")
    return wells


def _spectral_mse(x_seq, y_seq, eps=1e-8):
    if x_seq.ndim == 1: x_seq = x_seq[:, None]
    if y_seq.ndim == 1: y_seq = y_seq[:, None]
    T, C = x_seq.shape
    loss = 0.0
    for i in range(C):
        xf = np.abs(rfft(x_seq[:, i])); yf = np.abs(rfft(y_seq[:, i]))
        xf = xf / (np.linalg.norm(xf) + eps); yf = yf / (np.linalg.norm(yf) + eps)
        loss += float(np.mean((xf - yf)**2))
    return loss / C

def _grad_l1(x_seq, y_seq):
    if isinstance(x_seq, np.ndarray): x = torch.from_numpy(x_seq)
    else: x = x_seq
    if isinstance(y_seq, np.ndarray): y = torch.from_numpy(y_seq)
    else: y = y_seq
    if x.ndim == 1: x = x[:, None]
    if y.ndim == 1: y = y[:, None]
    dx = x[1:] - x[:-1]; dy = y[1:] - y[:-1]
    return F.smooth_l1_loss(dx, dy)

@torch.no_grad()
def _gather_sequence_inputs(ds, l, t, device, Tlen=None):
    L, Tn, C, N = ds.stack.shape
    half = ds.win // 2
    if Tlen is None: Tlen = min(128, N - 2*half)
    start = np.random.randint(half, max(half+1, N - half - Tlen))
    idxs  = range(start, start + Tlen)

    Xs, Y = [], []
    for tau in idxs:
        X = ds.stack[l, t, ds.angles_idx, tau-half:tau+half+1]
        Xn = (X - ds.X_mean[:, None]) / ds.X_std[:, None]
        Xs.append(torch.from_numpy(Xn.reshape(-1)).float())
        Y.append(ds.mod[l, t, ds.props_idx, tau])
    X_batch = torch.stack(Xs, 0).to(device)
    Y_true  = torch.tensor(np.stack(Y, 0), dtype=torch.float32)
    return X_batch, Y_true, np.array(list(idxs))

def aux_sequence_loss_step(model, ds, device, beta_spec=0.10, beta_grad=0.05, beta_tv=1e-4,
                           Tmc=6, Tlen=128):
    # If a blind-training label firewall is active, this optional auxiliary
    # routine may sample only from explicitly permitted training-well traces.
    allowed_lt = getattr(ds, "_label_visibility_lt", None)
    if allowed_lt is not None:
        allowed_lt = sorted(allowed_lt)
        if not allowed_lt:
            raise RuntimeError("aux_sequence_loss_step: no visible training labels under the active firewall.")
        l, t = allowed_lt[int(np.random.randint(0, len(allowed_lt)))]
    else:
        L, Tn, _, _ = ds.stack.shape
        l = np.random.randint(0, L); t = np.random.randint(0, Tn)
    X_batch, Y_true, _ = _gather_sequence_inputs(ds, l, t, device, Tlen=Tlen)
    model.train()
    mus = []
    for _ in range(Tmc):
        out = model(X_batch, return_kl=False)
        mu = out[0] if isinstance(out, tuple) else out
        mus.append(mu)
    mu_n = torch.stack(mus, 0).mean(0)         # [T,3] (Z空间)
    MU   = mu_n * torch.tensor(ds.Y_std)[None,:] + torch.tensor(ds.Y_mean)[None,:]  # 物理
    L_spec = _spectral_mse(MU.detach().cpu().numpy(), Y_true.numpy())
    L_grad = _grad_l1(MU, Y_true)
    L_tv   = (MU[1:] - MU[:-1]).pow(2).mean()
    loss = beta_spec * torch.tensor(L_spec, device=device) + beta_grad * L_grad + beta_tv * L_tv
    return loss

# ====== NEW: hard-sample weights (optional) ======
def compute_trace_grad_weights(ds, k=1.5, eps=1e-6):
    # 需要 ds.indices: 每个训练样本的 (l,t,tau)
    L, Tn, C, N = ds.stack.shape
    w_list = []
    for (l, t, tau) in ds.indices:
        tau_l = max(0, tau-1); tau_r = min(N-1, tau+1)
        y_l = ds.mod[l, t, ds.props_idx, tau_l]; y_r = ds.mod[l, t, ds.props_idx, tau_r]
        g   = np.abs(y_r - y_l).mean()
        w_list.append(g)
    w = np.array(w_list); w = (w - w.min()) / (w.max() - w.min() + eps)
    w = 1.0 + k * w
    return w.astype(np.float32)

# ====== NEW: per-channel temperature scaling + probability plots ======
# ====================== Uncertainty calibration ======================
@torch.no_grad()
def fit_channel_temperature(y_true_d, mu_d, std_d, eps=1e-12):
    """
    按通道拟合温度 tau_c，使得 E[(y-μ)^2] ≈ tau_c^2 * E[σ^2]
    返回：tau (3,), 以及校准后的 std_cal
    """
    import numpy as np
    num = np.mean((y_true_d - mu_d) ** 2, axis=0)          # (3,)
    den = np.mean((std_d) ** 2, axis=0) + eps              # (3,)
    tau = np.sqrt(np.clip(num / den, a_min=eps, a_max=None))
    std_cal = std_d * tau[None, :]
    return tau, std_cal


def save_tau_yaml(tau, out_dir, fname="calibration_tau.yaml"):
    import os, yaml
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, fname), "w") as f:
        yaml.safe_dump({ "tau_per_channel": [float(t) for t in tau] }, f, sort_keys=False)

def fit_temperature_per_channel(y_true_d, mu_d, std_d):
    num = np.mean((y_true_d - mu_d)**2, axis=0)
    den = np.mean(std_d**2, axis=0) + 1e-12
    return np.sqrt(num / den)  # (3,)

def apply_temperature(std_d, tau_vec):
    return std_d * tau_vec[None, :]

def plot_error_sigma_scatter(y_true_d, mu_d, std_d, out_path):
    err = np.abs(y_true_d - mu_d); labs = ["VP","VS","RHOB"]
    plt.figure(figsize=(12,4))
    for i in range(3):
        ax = plt.subplot(1,3,i+1)
        ax.scatter(std_d[:,i], err[:,i], s=6, alpha=.3)
        rho = np.corrcoef(std_d[:,i], err[:,i])[0,1]
        ax.set_title(f"{labs[i]}  corr(|e|,σ)={rho:.2f}"); ax.set_xlabel("σ"); ax.set_ylabel("|error|"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()

def plot_pit_histogram(y_true_d, mu_d, std_d, out_path, bins=20):
    z = (y_true_d - mu_d) / (std_d + 1e-12)
    pit = norm.cdf(z)
    labs=["VP","VS","RHOB"]; plt.figure(figsize=(12,4))
    for i in range(3):
        ax = plt.subplot(1,3,i+1)
        ax.hist(pit[:,i], bins=bins, range=(0,1), alpha=.85)
        ax.set_title(f"PIT — {labs[i]}"); ax.set_xlim(0,1); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()

def gaussian_crps(y, mu, sigma):
    z = (y - mu) / (sigma + 1e-12)
    return sigma * (z*(2*norm.cdf(z)-1) + 2*norm.pdf(z) - 1/np.sqrt(np.pi))

def plot_crps_hist(y_true_d, mu_d, std_d, out_path):
    crps = gaussian_crps(y_true_d, mu_d, std_d)
    labs=["VP","VS","RHOB"]; plt.figure(figsize=(12,4))
    for i in range(3):
        ax = plt.subplot(1,3,i+1)
        ax.hist(crps[:,i], bins=40, alpha=.85); ax.set_title(f"CRPS — {labs[i]}"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()
    return crps.mean(axis=0)
# === ADD: Student-t NLL 小工具 ===
def student_t_nll(err: torch.Tensor,
                  logvar: torch.Tensor,
                  df: float = 4.0,
                  sigma_floor: float = 0.05,
                  clamp_logvar=(-10.0, 6.0),
                  eps: float = 1e-6) -> torch.Tensor:
    """
    Independent Student-t NLL for heteroscedastic regression.
    err: (B,C) = (pred - y) or (y - pred) (only squared used)
    logvar: (B,C) predicted log-variance
    returns: nll elementwise (B,C)
    """
    df = float(df)
    logvar = torch.clamp(logvar, min=clamp_logvar[0], max=clamp_logvar[1])
    var = torch.exp(logvar).clamp_min(float(sigma_floor) ** 2)
    scale = torch.sqrt(var + eps)

    # log pdf: lgamma((ν+1)/2)-lgamma(ν/2)-0.5*log(νπ)-log(scale) - (ν+1)/2 * log(1 + (err/scale)^2 / ν)
    z2 = (err / scale) ** 2
    logC = (
        torch.lgamma(torch.tensor((df + 1.0) / 2.0, device=err.device, dtype=err.dtype))
        - torch.lgamma(torch.tensor(df / 2.0, device=err.device, dtype=err.dtype))
        - 0.5 * (math.log(df) + math.log(math.pi))
        - torch.log(scale)
    )
    logp = logC - 0.5 * (df + 1.0) * torch.log1p(z2 / df)
    nll = -logp
    return nll



# -------- 工程线/道 -> 体索引映射 + 自动标定 --------
def _validate_well_mapping(line_origin, trace_origin, line_scale, trace_scale,
                           line_offset, trace_offset):
    """Require user-supplied generic coordinates; no private field defaults."""
    values = dict(line_origin=line_origin, trace_origin=trace_origin,
                  line_scale=line_scale, trace_scale=trace_scale,
                  line_offset=line_offset, trace_offset=trace_offset)
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError("Explicit coordinate mapping is required; supply " +
                         ", ".join("--wells_" + name for name in missing))
    if not all(np.isfinite(float(value)) for value in values.values()):
        raise ValueError("Explicit coordinate mapping values must be finite.")
    if float(line_scale) == 0 or float(trace_scale) == 0:
        raise ValueError("Explicit coordinate mapping scales must be nonzero.")


def _validate_well_mapping_args(args):
    """Synthetic pseudo-well branch requires no external coordinate mapping."""
    if getattr(args, "wells_xlsx", ""):
        _validate_well_mapping(**{name: getattr(args, "wells_" + name, None)
                                 for name in ("line_origin", "trace_origin", "line_scale",
                                              "trace_scale", "line_offset", "trace_offset")})


def map_wells_to_volume(
    wells_raw, L, T, swap=False, one_based=True,
    line_origin=None, trace_origin=None,
    line_scale=None, trace_scale=None,
    line_offset=None, trace_offset=None, round_mode="round", clip=True,
    verbose=True   # ← 新增：控制是否打印日志
):
    _validate_well_mapping(line_origin, trace_origin, line_scale, trace_scale, line_offset, trace_offset)
    wr = np.asarray(wells_raw, dtype=float)
    if wr.ndim != 2 or wr.shape[1] < 2:
        raise ValueError(f"wells_raw 维度异常：{wr.shape}")
    if wr.shape[1] > 2: wr = wr[:, -2:]
    if swap: wr = wr[:, [1, 0]]
    if one_based: wr = wr - 1.0

    finite_mask0 = np.isfinite(wr).all(axis=1)
    wr = wr[finite_mask0]
    if wr.size == 0:
        if verbose: print("[WARN] wells 全部非有限，返回空")
        return np.empty((0,2), dtype=np.int32)

    # 打印点 #1：输入范围
    if verbose:
        print(f"[INFO] wells 输入范围：line[{wr[:,0].min():.3f},{wr[:,0].max():.3f}] "
              f"trace[{wr[:,1].min():.3f},{wr[:,1].max():.3f}]")

    line_idx_f  = (wr[:,0] - line_origin)  * line_scale  + line_offset
    trace_idx_f = (wr[:,1] - trace_origin) * trace_scale + trace_offset

    if   round_mode == "floor": line_idx, trace_idx = np.floor(line_idx_f), np.floor(trace_idx_f)
    elif round_mode == "ceil":  line_idx, trace_idx = np.ceil(line_idx_f),  np.ceil(trace_idx_f)
    else:                       line_idx, trace_idx = np.rint(line_idx_f),  np.rint(trace_idx_f)

    mask_fin = np.isfinite(line_idx) & np.isfinite(trace_idx)
    line_idx, trace_idx = line_idx[mask_fin], trace_idx[mask_fin]
    if line_idx.size == 0:
        if verbose: print("[WARN] 映射结果全 NaN/Inf")
        return np.empty((0,2), dtype=np.int32)

    wells_mapped = np.stack([line_idx, trace_idx], axis=1)
    if clip:
        wells_mapped[:,0] = np.clip(wells_mapped[:,0], 0, L-1)
        wells_mapped[:,1] = np.clip(wells_mapped[:,1], 0, T-1)
        dropped_oor = 0
    else:
        in_mask = (wells_mapped[:,0] >= 0) & (wells_mapped[:,0] < L) & \
                  (wells_mapped[:,1] >= 0) & (wells_mapped[:,1] < T)
        dropped_oor = int((~in_mask).sum())
        wells_mapped = wells_mapped[in_mask]

    before = wells_mapped.shape[0]
    wells_mapped = wells_mapped.astype(np.int64)
    if wells_mapped.size > 0:
        wells_mapped = np.unique(wells_mapped, axis=0)
    dedup = before - wells_mapped.shape[0]

    # 打印点 #2～#3：映射后范围与统计
    if wells_mapped.size > 0:
        if verbose:
            print(f"[INFO] 映射后范围：line[{wells_mapped[:,0].min()},{wells_mapped[:,0].max()}] "
                  f"trace[{wells_mapped[:,1].min()},{wells_mapped[:,1].max()}]")
    else:
        if verbose: print("[WARN] 映射后无有效井点")

    if verbose:
        print(f"[INFO] 有效井点 {wells_mapped.shape[0]} "
              f"(越界移除:{dropped_oor}, 去重:{dedup}, clip={clip})")

    return wells_mapped.astype(np.int32)


def auto_calibrate_wells(
    wells_raw, L, T,
    line_origin=None, trace_origin=None,
    line_scale=None, trace_scale=None,
    line_offset=None, trace_offset=None, verbose=True, out_dir=None
):
    _validate_well_mapping(line_origin, trace_origin, line_scale, trace_scale, line_offset, trace_offset)
    swaps = [False, True]; one_baseds = [True, False]; rounds = ["round","floor","ceil"]
    scale_mults = [0.9, 1.0, 1.1, 1.25]; offsets = [-2.0, -1.0, 0.0, 1.0, 2.0]

    def score(m):
        if m.size == 0: return (-1, 10**9)
        in_mask = (m[:,0] >= 0) & (m[:,0] < L) & (m[:,1] >= 0) & (m[:,1] < T)
        uniq = np.unique(m[in_mask], axis=0).shape[0]
        return (uniq, -abs(uniq - m.shape[0]))  # 多且不越界优先

    best_s = None; best_cfg=None; wr = np.asarray(wells_raw, dtype=float)
    for sw in swaps:
        for ob in one_baseds:
            for rd in rounds:
                for sml in scale_mults:
                    for smt in scale_mults:
                        for ofl in offsets:
                            for oft in offsets:
                                # 搜索阶段（试算）：不打印
                                m = map_wells_to_volume(
                                    wr, L, T, swap=sw, one_based=ob,
                                    line_origin=line_origin, trace_origin=trace_origin,
                                    line_scale=line_scale * sml, trace_scale=trace_scale * smt,
                                    line_offset=line_offset + ofl, trace_offset=trace_offset + oft,
                                    round_mode=rd, clip=False, verbose=False
                                )

                                # 最终确定（clip=True）：打印
                                best = map_wells_to_volume(
                                    wr, L, T, swap=sw, one_based=ob,
                                    line_origin=line_origin, trace_origin=trace_origin,
                                    line_scale=line_scale * sml, trace_scale=trace_scale * smt,
                                    line_offset=line_offset + ofl, trace_offset=trace_offset + oft,
                                    round_mode=rd, clip=True, verbose=True
                                )

                                s = score(m)
                                if best_s is None or s > best_s:
                                    best_s, best_cfg = s, (sw, ob, rd, sml, smt, ofl, oft)
    if best_cfg is None:
        if verbose: print("[AUTO-WELLS] 无可用组合")
        return np.empty((0,2), dtype=np.int32), {}

    sw, ob, rd, sml, smt, ofl, oft = best_cfg
    best = map_wells_to_volume(
        wr, L, T, swap=sw, one_based=ob,
        line_origin=line_origin, trace_origin=trace_origin,
        line_scale=line_scale*sml, trace_scale=trace_scale*smt,
        line_offset=line_offset+ofl, trace_offset=trace_offset+oft,
        round_mode=rd, clip=True
    )
    params = {
        "swap": sw, "one_based": ob, "round_mode": rd,
        "line_origin": line_origin, "trace_origin": trace_origin,
        "line_scale": line_scale*sml, "trace_scale": trace_scale*smt,
        "line_offset": line_offset+ofl, "trace_offset": trace_offset+oft
    }
    if verbose:
        print(f"[AUTO-WELLS] best in-bounds wells = {best.shape[0]}")
        print(f"[AUTO-WELLS] best params: {params}")
    if out_dir:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "wells_autocalib.json"), "w", encoding="utf-8") as f:
                json.dump(params, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print("[AUTO-WELLS] 保存失败：", e)
    return best, params

def _spectral_stats_and_loss(seq_pred: torch.Tensor,
                             seq_true: torch.Tensor,
                             fs_hz: float,
                             fband=(5.0, 200.0)) -> torch.Tensor:
    """
    seq_*: (M, T, C)  —— 在 GPU 上即可；该函数全程 GPU
    返回：|centroid_pred-true| + |bw6db_pred-true| 的 L1
    """
    device = seq_pred.device
    assert seq_pred.shape == seq_true.shape, "seq_pred/seq_true 形状必须一致"
    M, T, C = seq_pred.shape

    # rFFT over time dim (dim=1)
    Sp = torch.abs(rfft(seq_pred, dim=1)) + 1e-12    # (M, T/2+1, C)
    St = torch.abs(rfft(seq_true, dim=1)) + 1e-12

    # 频率轴（GPU）
    freq = rfftfreq(T, d=1.0 / fs_hz).to(device)     # (T/2+1,)
    band = (freq >= fband[0]) & (freq <= fband[1])
    Sp = Sp[:, band, :]                               # (M, K, C)
    St = St[:, band, :]
    f  = freq[band].view(1, -1, 1)                    # (1, K, 1)

    # 频谱质心
    cen_p = (Sp * f).sum(dim=1) / (Sp.sum(dim=1) + 1e-12)  # (M, C)
    cen_t = (St * f).sum(dim=1) / (St.sum(dim=1) + 1e-12)

    # -6 dB 带宽（以 1/sqrt(2) 阈值近似）
    def _bw_6db(S, f_lin):  # S: (M,K,C), f_lin: (K,)
        M, K, C = S.shape
        thr = S.amax(dim=1, keepdim=True) / 2**0.5         # (M,1,C)
        mask = (S >= thr)                                   # (M,K,C)
        idx = torch.arange(K, device=S.device).view(1, K, 1)
        left  = (mask * idx).argmax(dim=1)                  # (M,C)
        right = (mask * (K - 1 - idx)).argmax(dim=1)
        right = (K - 1) - right
        f_flat = f_lin.view(1, K).expand(M, K)              # (M,K)
        fL = torch.gather(f_flat, 1, left.clamp(0, K - 1))
        fR = torch.gather(f_flat, 1, right.clamp(0, K - 1))
        return (fR - fL)                                    # (M,C)

    bw_p = _bw_6db(Sp, f.squeeze(0))
    bw_t = _bw_6db(St, f.squeeze(0))

    centroid_loss  = torch.mean(torch.abs(cen_p - cen_t))
    bandwidth_loss = torch.mean(torch.abs(bw_p  - bw_t))
    return centroid_loss + bandwidth_loss

def cyclical_beta(epoch_idx: int, iter_idx: int, iters_per_epoch: int,
                  beta_max: float = 5e-6, mode: str = "cosine") -> float:
    """
    余弦/三角循环 KL 退火：每个 epoch 内从 ~0 -> beta_max -> ~0.5*beta_max。
    - epoch_idx: 从 1 开始
    - iter_idx : 当前 batch 索引，从 0 开始
    - iters_per_epoch: 本 epoch 的 batch 数
    - beta_max: 你的 args.beta_kl 作为上界
    """
    if iters_per_epoch <= 1:
        return beta_max * 0.5
    phase = (iter_idx + 1) / float(iters_per_epoch)  # (0,1]
    if mode == "cosine":
        # 先上升到 1，再回落到 0.5（平滑）
        up = 0.5 * (1 - math.cos(math.pi * min(phase * 2, 1.0)))  # 0->1
        if phase <= 0.5:
            v = up
        else:
            # 从 1 回落到 0.5
            tail_phase = (phase - 0.5) / 0.5  # 0->1
            v = 1.0 - 0.5 * tail_phase
        return beta_max * float(v)
    else:
        # 线性三角：0->1->0.5
        if phase <= 0.5:
            v = phase / 0.5
        else:
            v = 1.0 - 0.5 * ((phase - 0.5) / 0.5)
        return beta_max * float(v)

# ====================== Aux losses & schedules ======================
def seq_aux_loss(pred, target, metas, w_shape=0.6):
    """
    针对同一 (line, trace) 的时间序列做辅助约束：
    - 一阶差分一致性（形状保持）
    - 二阶差分（平滑/薄层不失真时可减小权重）
    返回：标量 loss
    """
    import torch, math
    device = pred.device
    B, D = pred.shape

    # 将 batch 内样本按 (l,t) 分组并按 tau 排序
    groups = {}
    for i, m in enumerate(metas):
        # metas: (l, t, tau, is_well, gidx) —— 你上次已按此返回
        l, t, tau = int(m[0]), int(m[1]), int(m[2])
        groups.setdefault((l, t), []).append((tau, i))

    if not groups:
        return torch.tensor(0.0, device=device)

    d1_terms, d2_terms = [], []
    for _, lst in groups.items():
        if len(lst) < 3:  # 至少 3 个点才算二阶
            continue
        lst.sort(key=lambda z: z[0])  # 按 tau
        idxs = torch.tensor([j for (_, j) in lst], device=device, dtype=torch.long)

        p = torch.index_select(pred, 0, idxs).contiguous()
        y = torch.index_select(target, 0, idxs).contiguous()

        # 一阶差分
        dp = p[1:] - p[:-1]
        dy = y[1:] - y[:-1]
        d1 = torch.nn.functional.smooth_l1_loss(dp, dy, reduction='mean', beta=0.5)
        d1_terms.append(d1)

        # 二阶差分（可更弱）
        ddp = dp[1:] - dp[:-1]
        ddy = dy[1:] - dy[:-1]
        d2 = torch.nn.functional.smooth_l1_loss(ddp, ddy, reduction='mean', beta=0.5)
        d2_terms.append(d2)

    if len(d1_terms) == 0:
        return torch.tensor(0.0, device=device)

    d1_mean = torch.stack(d1_terms).mean()
    d2_mean = torch.stack(d2_terms).mean() if len(d2_terms) > 0 else pred.new_tensor(0.0)

    # 组合：一阶主导，二阶较弱
    return d1_mean + w_shape * d2_mean


def anneal_weight(epoch, *,
                  warmup=5, peak=1.0, hold=0, cool_start=None, cool_end=None, floor=0.3, mode="cos"):
    """
    通用退火曲线：warmup -> (可选)hold -> cool 到 floor
    - cool_start/cool_end: 若为 None，则不降温
    - mode: "cos" 更平滑
    """
    import math
    e = float(epoch)
    if e <= warmup:
        if mode == "cos":
            return peak * 0.5 * (1 - math.cos(math.pi * e / warmup))
        return peak * (e / warmup)

    if hold > 0 and e <= warmup + hold:
        return peak

    if (cool_start is None) or (cool_end is None) or (e < cool_start):
        return peak

    if e >= cool_end:
        return floor

    # 线性或余弦降温
    frac = (e - cool_start) / max(1.0, (cool_end - cool_start))
    if mode == "cos":
        return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * frac))
    return peak - (peak - floor) * frac

# === ADD: per-channel temperature module ===
class PerChannelTemp(torch.nn.Module):
    def __init__(self, C: int, init_tau: float = 1.0):
        super().__init__()
        # 原始参数存放在 Raw 空间，用 softplus+1 做正且 >=1 的约束
        init_raw = np.log(np.exp(init_tau - 1.0) - 1.0 + 1e-6)
        self.tau_raw = torch.nn.Parameter(torch.full((C,), float(init_raw)))
        # 默认先冻结，训练到一半再解冻（见 train loop）
        self.tau_raw.requires_grad_(False)

    def forward(self, sigma):  # sigma: (..., C)
        tau = F.softplus(self.tau_raw) + 1.0
        return sigma * tau, tau.detach()
# === ADD: 序列拼装 & 频谱工具 ===
def _gather_sequences_from_batch(
    pred,
    y,
    metas,
    denormalize_fn=None,
    min_len=16,
    use_diff=True,
    detach=False,
    pad_value=0.0,
    debug=False,
):
    """
    从当前 batch 按 (line, trace) 聚合，按 tau 升序凑出时间序列。

    返回:
      seq_pred, seq_true: [M, T, C]  (pad 到同长度)
      若没有任何组满足 min_len，则返回 (None, None)

    改动点：
      - denormalize_fn 允许为 None（identity）
      - 可控 detach（默认 False，允许谱/lowfreq loss 回传到 pred）
      - debug 输出 batch 内可用 trace 数量与长度分布
    """
    import torch
    import numpy as np

    # --------- 兼容 metas 为 list/tuple，且 meta 结构为 (l,t,tau,is_well) ----------
    B = int(pred.shape[0])
    C = int(pred.shape[1])

    groups = {}  # (l,t) -> [(tau, idx)]
    for i in range(B):
        m = metas[i]
        # 保险：meta 可能不是 tuple/list
        if not isinstance(m, (list, tuple)) or len(m) < 3:
            continue
        l, t, tau = int(m[0]), int(m[1]), int(m[2])
        groups.setdefault((l, t), []).append((tau, i))

    if debug:
        lens = [len(v) for v in groups.values()]
        if len(lens) == 0:
            print("[SEQ][DEBUG] no valid (l,t,tau) metas in this batch.")
        else:
            print(f"[SEQ][DEBUG] traces_in_batch={len(lens)} "
                  f"len_min={min(lens)} len_med={int(np.median(lens))} len_max={max(lens)} "
                  f"min_len={min_len}")

    # --------- denormalize_fn: None -> identity ----------
    def _denorm(z):
        if denormalize_fn is None:
            return z
        out = denormalize_fn(z)
        # 如果外部 denormalize_fn 返回了 numpy，会断梯度；这里强制转回 torch（但梯度已断）
        if torch.is_tensor(out):
            return out
        return torch.as_tensor(out, device=z.device, dtype=z.dtype)

    seq_pred_list, seq_true_list = [], []
    kept = 0
    dropped = 0

    for _, lst in groups.items():
        if len(lst) < int(min_len):
            dropped += 1
            continue

        kept += 1
        lst.sort(key=lambda z: z[0])
        idxs = [j for (_, j) in lst]

        MU = _denorm(pred[idxs])  # (T,C)
        YY = _denorm(y[idxs])     # (T,C)

        if detach:
            MU = MU.detach()
            YY = YY.detach()

        if use_diff:
            MU = MU[1:] - MU[:-1]
            YY = YY[1:] - YY[:-1]

        seq_pred_list.append(MU)
        seq_true_list.append(YY)

    if debug:
        print(f"[SEQ][DEBUG] kept_traces={kept} dropped_traces={dropped} "
              f"(reason: len < min_len)")

    if len(seq_pred_list) == 0:
        return None, None

    # --------- pad 到同长度 ----------
    T_max = max(int(s.shape[0]) for s in seq_pred_list)

    def _pad_to(s, T):
        if int(s.shape[0]) == int(T):
            return s
        pad = torch.full(
            (int(T) - int(s.shape[0]), C),
            float(pad_value),
            dtype=s.dtype,
            device=s.device
        )
        return torch.cat([s, pad], dim=0)

    seq_pred = torch.stack([_pad_to(s, T_max) for s in seq_pred_list], dim=0)  # [M,T,C]
    seq_true = torch.stack([_pad_to(s, T_max) for s in seq_true_list], dim=0)  # [M,T,C]

    return seq_pred, seq_true




def _spectral_stats_and_loss(seq_pred: torch.Tensor,
                             seq_true: torch.Tensor,
                             fs_hz: float,
                             fband: tuple = (5.0, 200.0),
                             mode: str = "centroid+bw",
                             reduce: str = "mean"):
    """
    seq_*: [M, T, C]，按时间维做 rFFT；比较频谱质心 & -6dB 带宽（只比形状）
    返回: freq_loss (scalar)
    """
    assert seq_pred.shape == seq_true.shape, "pred/true shape mismatch for spectral loss"
    M, T, C = seq_pred.shape
    # rFFT over time
    Fp = torch.fft.rfft(seq_pred, dim=1)       # [M, F, C]
    Ft = torch.fft.rfft(seq_true, dim=1)
    Pp = (Fp.real**2 + Fp.imag**2) + 1e-12
    Pt = (Ft.real**2 + Ft.imag**2) + 1e-12
    # 归一化功率谱（比较形状）
    Pp = Pp / Pp.sum(dim=1, keepdim=True)
    Pt = Pt / Pt.sum(dim=1, keepdim=True)
    # 频率轴 & 频带裁剪
    # rfftfreq: 长度 = T//2 + 1
    freq = torch.fft.rfftfreq(T, d=1.0/fs_hz).to(Pp.device)   # [F]
    fmin, fmax = fband
    band = (freq >= fmin) & (freq <= fmax)
    if band.sum() < 4:  # 带宽太窄直接跳过
        return seq_pred.new_tensor(0.0)

    Pp_b = Pp[:, band, :]   # [M,K,C]
    Pt_b = Pt[:, band, :]
    f_b  = freq[band].view(1, -1, 1)  # [1,K,1]

    # 频谱质心
    cen_p = (Pp_b * f_b).sum(dim=1) / (Pp_b.sum(dim=1) + 1e-12)  # [M,C]
    cen_t = (Pt_b * f_b).sum(dim=1) / (Pt_b.sum(dim=1) + 1e-12)

    # -6dB 带宽（相对峰值），用线性插值近似
    def _bw_6db(P):
        # P: [M,K,C] 已裁带
        M, K, C = P.shape
        # 归一化相对幅度
        peak = P.max(dim=1, keepdim=True).values  # [M,1,C]
        thr  = peak / math.sqrt(2.0)             # [M,1,C]
        # 找峰位置
        idx_peak = P.argmax(dim=1)               # [M,C]
        # 左右过阈近似（逐通道逐样本 loop，K 通常不大，开销很小）
        bw = torch.zeros(M, C, device=P.device, dtype=P.dtype)
        fb = f_b[0,:,0]  # [K]
        for m in range(M):
            for c in range(C):
                k0 = int(idx_peak[m, c].item())
                # 向左
                iL = k0
                while iL > 0 and P[m, iL, c] >= thr[m, 0, c]:
                    iL -= 1
                fL = fb[iL]
                # 向右
                iR = k0
                while iR < K-1 and P[m, iR, c] >= thr[m, 0, c]:
                    iR += 1
                fR = fb[iR]
                bw[m, c] = max(0.0, (fR - fL))
        return bw  # [M,C]

    bw_p = _bw_6db(Pp_b)
    bw_t = _bw_6db(Pt_b)

    # L1/L2 都可，这里用 L1 更鲁棒
    cen_loss = (cen_p - cen_t).abs()
    bw_loss  = (bw_p  - bw_t ).abs()
    if reduce == "mean":
        return (cen_loss.mean() + bw_loss.mean()) * 0.5
    else:
        return (cen_loss + bw_loss) * 0.5

def _safe_corrcoef_1d(a: np.ndarray, b: np.ndarray, eps=1e-12) -> float:
    """
    更稳的 1D NCC：
    - 自动过滤 NaN/Inf
    - 方差太小直接返回 nan（退化，不要硬算出 1.0）
    - 最终裁剪到 [-1, 1]（防数值飘）
    """
    import numpy as np

    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)

    if a.size < 2 or b.size < 2:
        return float("nan")

    # 过滤非有限值（非常关键）
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    a = a[m]
    b = b[m]

    ma = a.mean()
    mb = b.mean()
    da = a - ma
    db = b - mb

    va = float(np.mean(da * da))
    vb = float(np.mean(db * db))
    if (va < float(eps)) or (vb < float(eps)):
        return float("nan")

    cov = float(np.mean(da * db))
    ncc = cov / (np.sqrt(va * vb) + float(eps))

    # 防止数值误差略微超界
    if not np.isfinite(ncc):
        return float("nan")
    ncc = float(np.clip(ncc, -1.0, 1.0))
    return ncc


def _build_seq_dict_from_batch(pred, y, metas, denorm_t, min_len=16, use_diff=False):
    """
    聚合 batch 得到 dict[(l,t)] -> (taus, MU, YY)  (numpy)
    pred/y: torch [B,3], metas: list of (l,t,tau,is_well)
    denorm_t: torch版反归一化函数 (tensor->tensor)
    """
    groups = {}
    B = pred.shape[0]
    for i in range(B):
        l, t, tau, _ = metas[i]
        key = (int(l), int(t))
        groups.setdefault(key, []).append((int(tau), i))

    out = {}
    for key, lst in groups.items():
        if len(lst) < min_len:
            continue
        lst.sort(key=lambda z: z[0])
        taus = np.array([tt for (tt, _) in lst], dtype=np.int32)
        idxs = [j for (_, j) in lst]

        MU = denorm_t(pred[idxs]).detach().cpu().numpy()  # (T,3)
        YY = denorm_t(y[idxs]).detach().cpu().numpy()

        if use_diff:
            MU = MU[1:] - MU[:-1]
            YY = YY[1:] - YY[:-1]
            taus = taus[1:]

        out[key] = (taus, MU, YY)
    return out
def sanity_corr_inputs(a, b, name="CONT"):
    """
    连续性/NCC 输入健检：
    - 展平
    - 过滤 NaN/Inf
    - 打印方差、长度、是否同一对象（同一块内存/引用）
    - 方差过小给出警告（NCC 易退化为 nan 或假 1.0）
    """
    import numpy as np

    a0 = np.asarray(a)
    b0 = np.asarray(b)

    # 展平（用 float64 稳一点）
    a = np.asarray(a0, dtype=np.float64).reshape(-1)
    b = np.asarray(b0, dtype=np.float64).reshape(-1)

    if a.size == 0 or b.size == 0:
        print(f"[{name}][WARN] empty arrays (a.size={a.size}, b.size={b.size})")
        return

    # 过滤非有限值
    m = np.isfinite(a) & np.isfinite(b)
    a_f = a[m]
    b_f = b[m]

    if a_f.size < 2 or b_f.size < 2:
        print(f"[{name}][WARN] too few finite samples after filtering: "
              f"finite={int(m.sum())}/{a.size}")
        return

    va = float(np.var(a_f))
    vb = float(np.var(b_f))

    # 是否同一对象 / 是否共享内存（帮助排查“拿同一个数组算相关=1.0”）
    same_object = (a0 is b0)
    share_mem = False
    try:
        share_mem = np.shares_memory(a0, b0)
    except Exception:
        share_mem = False

    print(f"[{name}][SANITY] finite={int(m.sum())}/{a.size} "
          f"var(a)={va:.3e} var(b)={vb:.3e} "
          f"same_object={same_object} share_mem={share_mem}")

    if va < 1e-12 or vb < 1e-12:
        print(f"[{name}][WARN] variance too small -> NCC may be ill-defined/degenerate.")

def compute_continuity_metrics(seq_dict, mode="trace", channel_wise=True,
                               min_common=8, sanity=False, var_eps=1e-12):
    """
    seq_dict: {(l,t):(taus, MU, YY)}
    mode: "trace" 比 (l,t) vs (l,t+1); "line" 比 (l,t) vs (l+1,t)
    返回：dict:
      - mean_ncc, mean_l1
      - (optional) ncc_ch, l1_ch
      - pairs: used neighbor pairs count
      - skipped_var: how many pairs skipped due to tiny variance
      - skipped_common: how many pairs skipped due to too few common taus
    """
    import numpy as np

    ncc_list = []
    l1_list = []
    ncc_ch = [[], [], []]
    l1_ch  = [[], [], []]

    pairs = 0
    skipped_var = 0
    skipped_common = 0

    for (l, t), (taus, MU, _) in seq_dict.items():
        nb = (l, t + 1) if mode == "trace" else (l + 1, t)
        if nb not in seq_dict:
            continue
        taus2, MU2, _ = seq_dict[nb]

        # 对齐 tau（取交集）
        set1 = {int(x): i for i, x in enumerate(taus)}
        set2 = {int(x): i for i, x in enumerate(taus2)}
        common = sorted(set(set1.keys()) & set(set2.keys()))
        if len(common) < int(min_common):
            skipped_common += 1
            continue

        i1 = np.array([set1[c] for c in common], dtype=np.int64)
        i2 = np.array([set2[c] for c in common], dtype=np.int64)

        A = MU[i1]    # (Tc,3)
        B = MU2[i2]   # (Tc,3)

        # ----------------------------
        # overall: NCC + L1
        # ----------------------------
        a = np.asarray(A, dtype=np.float64).reshape(-1)
        b = np.asarray(B, dtype=np.float64).reshape(-1)

        if sanity:
            sanity_corr_inputs(a, b, name=f"CONT/{mode}/overall")

        va = float(np.var(a))
        vb = float(np.var(b))
        if (va < float(var_eps)) or (vb < float(var_eps)):
            # 方差太小：NCC 退化，直接跳过（避免 nan 或 1.0 假象）
            skipped_var += 1
            continue

        ncc = _safe_corrcoef_1d(a, b)
        l1  = float(np.mean(np.abs(A - B)))

        pairs += 1
        if np.isfinite(ncc):
            ncc_list.append(float(ncc))
        if np.isfinite(l1):
            l1_list.append(float(l1))

        # ----------------------------
        # channel-wise
        # ----------------------------
        if channel_wise:
            C = int(A.shape[1])
            # 防呆：如果不是 3 通道，也能跑
            if C != 3:
                # 动态扩展容器
                if len(ncc_ch) != C:
                    ncc_ch = [[] for _ in range(C)]
                    l1_ch  = [[] for _ in range(C)]

            for c in range(C):
                ac = np.asarray(A[:, c], dtype=np.float64).reshape(-1)
                bc = np.asarray(B[:, c], dtype=np.float64).reshape(-1)

                if sanity:
                    sanity_corr_inputs(ac, bc, name=f"CONT/{mode}/ch{c}")

                vac = float(np.var(ac))
                vbc = float(np.var(bc))
                if (vac < float(var_eps)) or (vbc < float(var_eps)):
                    continue  # 单通道退化，跳过该通道 NCC

                ncc_c = _safe_corrcoef_1d(ac, bc)
                l1_c  = float(np.mean(np.abs(A[:, c] - B[:, c])))

                if np.isfinite(ncc_c):
                    ncc_ch[c].append(float(ncc_c))
                if np.isfinite(l1_c):
                    l1_ch[c].append(float(l1_c))

    out = {
        "mean_ncc": float(np.nanmean(ncc_list)) if len(ncc_list) else float("nan"),
        "mean_l1":  float(np.nanmean(l1_list))  if len(l1_list) else float("nan"),
        "pairs": int(pairs),
        "skipped_common": int(skipped_common),
        "skipped_var": int(skipped_var),
    }

    if channel_wise:
        out["ncc_ch"] = [float(np.nanmean(x)) if len(x) else float("nan") for x in ncc_ch]
        out["l1_ch"]  = [float(np.nanmean(x)) if len(x) else float("nan") for x in l1_ch]

    return out



# ====================== Dataset ======================
def _ricker_vec(L=101, dt=0.001, fdom=45.0):
    t = (np.arange(L, dtype=np.float32) - L//2) * dt
    x = np.pi * fdom * t
    w = (1.0 - 2.0 * x**2) * np.exp(-x**2)
    return w.astype(np.float32)
import torch
from torch.utils.data import Dataset
from scipy.signal import fftconvolve

class VolumeWindowDataset(Dataset):
    def __init__(self, stack4d, mod4d, angles_idx=(0,1,2), props_idx=(0,1,2),
                 win=9, time_stride=1, mode='full',
                 line_stride=1, trace_stride=1, phase_line=0, phase_trace=0,
                 wells=None, well_radius=6, far_keep_ratio=0.1,
                 fdom_bl=8.0, dt=0.001, build_bl=True,
                 line_ctx=1,                      # 2.5D 横向上下文条数（奇数）
                 add_line_diff: bool = False,  # ✅ 是否拼接 center-diff 特征（推荐 True 来抓局部结构）
                 force_lt=None,
                 defer_norm=False,                # True: 先不算 norm，split 后再调用 recompute_norm_stats
                 norm_seed=12345,
                 norm_max_samples=20000,
                 norm_indices=None,               # ✅ 如果传了：只用这些 sample indices 计算 mean/std（推荐传 train_indices）
                 norm_exclude_lt=None,            # ✅ 统计时排除某些 (l,t)（比如 LOOW & 2.5D 邻域）
                 # ✅ NEW: Scheme-A norm (angle × time-in-window)
                 norm_scheme: str = "angle_time",  # "angle_time"(推荐) / "angle"（旧）
                 norm_std_floor: float = 1e-3,  # std 下限，防止极弱点放大爆炸
                 norm_gain_cap: float = 20.0,  # 最大放大倍数 cap（1/std 的上限）
                 add_time_position: bool = False,  # supervised-well-independent positional seismic feature
                 ):
        super().__init__()
        assert stack4d.shape[0] == mod4d.shape[0] and stack4d.shape[1] == mod4d.shape[1] and stack4d.shape[3] == \
               mod4d.shape[3], \
            f"shape mismatch: stack={stack4d.shape}, mod={mod4d.shape} (need L,T,N match)"
        self.stack = stack4d.astype(np.float32)
        self.mod = mod4d.astype(np.float32)
        self.angles_idx = tuple(angles_idx)
        self.props_idx = tuple(props_idx)
        assert len(self.angles_idx) >= 1 and len(self.props_idx) == 3

        self.win = int(win)
        self.time_stride = int(time_stride)
        assert self.win % 2 == 1
        self.mode = mode

        self.line_stride = int(line_stride)
        self.trace_stride = int(trace_stride)
        self.phase_line = int(phase_line) % max(1, self.line_stride)
        self.phase_trace = int(phase_trace) % max(1, self.trace_stride)

        self.wells = np.asarray(wells, dtype=int) if (wells is not None and len(wells) > 0) else None
        self.well_radius = int(well_radius)
        self.far_keep_ratio = float(far_keep_ratio)

        # ✅ line_ctx 设置
        self.line_ctx = int(line_ctx)
        assert self.line_ctx % 2 == 1 and self.line_ctx >= 1, "line_ctx 必须是 >=1 的奇数（1/3/5/7...）"
        self.add_line_diff = bool(add_line_diff)
        self.add_time_position = bool(add_time_position)
        # ✅ FORCE_LT PATCH
        self.force_lt = force_lt
        # dims
        L, T, A, N = self.stack.shape
        self.L, self.T, self.A, self.N = int(L), int(T), int(A), int(N)

        # =========================
        # Band-limited labels. In the Marmousi2 blind-PW3 experiment this is
        # deliberately deferred until after the train/holdout split.
        # =========================
        self._fdom_bl = float(fdom_bl)
        self._dt_bl = float(dt)
        self.mod_bl = None
        self._mod_bl_allowed_lt = None  # None means all (l,t) traces are available
        self._label_visibility_lt = None  # optional supervision firewall
        if build_bl:
            self.build_bandlimited_labels(allowed_lt=None, log_label="ALL_DATA")

        # =========================
        # build samples (l,t,tau)
        # =========================
        h = self.win // 2
        if self.mode == 'full':
            lt = [(l, t) for l in range(L) for t in range(T)]
        elif self.mode == 'spatial':
            lt = [(l, t) for l in range(L) for t in range(T)
                  if (l % self.line_stride == self.phase_line) and (t % self.trace_stride == self.phase_trace)]
        else:
            assert self.wells is not None and len(self.wells) > 0, "wellhood 模式需要 wells"
            mask = np.zeros((L, T), dtype=bool)
            wells_valid = []
            for wl, wt in self.wells:
                if 0 <= wl < L and 0 <= wt < T:
                    wells_valid.append((wl, wt))
            for wl, wt in wells_valid:
                l0, l1 = max(0, wl - self.well_radius), min(L - 1, wl + self.well_radius)
                t0, t1 = max(0, wt - self.well_radius), min(T - 1, wt + self.well_radius)
                mask[l0:l1 + 1, t0:t1 + 1] = True
            near = [(l, t) for l in range(L) for t in range(T) if mask[l, t]]
            far = [(l, t) for l in range(L) for t in range(T) if not mask[l, t]]
            keep = max(0, int(len(far) * self.far_keep_ratio))
            if keep > 0 and len(far) > 0:
                rng = np.random.default_rng(12345)
                far = [far[i] for i in rng.choice(len(far), size=keep, replace=False)]
            else:
                far = []
            lt = near + far
            random.shuffle(lt)
        # ==========================================================
        # ✅ FORCE_LT PATCH: 确保某些 (l,t) 一定出现在 lt 中
        #   - 解决 mode='wellhood' 时稀疏采样导致 LOOW core/区域缺失
        # ==========================================================
        if self.force_lt is not None and len(self.force_lt) > 0:
            extra = []
            for (l, t) in self.force_lt:
                l, t = int(l), int(t)
                if 0 <= l < L and 0 <= t < T:
                    extra.append((l, t))

            if len(extra) > 0:
                lt_set = set((int(a), int(b)) for (a, b) in lt)
                before = len(lt_set)
                lt_set.update(extra)
                after = len(lt_set)
                added = after - before
                if added > 0:
                    print(f"[DATA][FORCE_LT] added {added} forced (l,t) into lt (total unique lt={after}).")
                # 顺序不重要：直接 list
                lt = list(lt_set)
        samples = []
        for (l, t) in lt:
            for tau in range(h, N - h, self.time_stride):
                samples.append((l, t, tau))
        self.samples = np.array(samples, dtype=np.int32)

        # =========================
        # mark well samples (by (l,t))
        # =========================
        self._wells_set = set()
        if self.wells is not None and len(self.wells) > 0:
            if self.well_radius <= 0:
                for wl, wt in self.wells:
                    self._wells_set.add((int(wl), int(wt)))
            else:
                R = self.well_radius
                for wl, wt in self.wells:
                    for li in range(max(0, wl - R), min(L - 1, wl + R) + 1):
                        for ti in range(max(0, wt - R), min(T - 1, wt + R) + 1):
                            self._wells_set.add((int(li), int(ti)))

        self.is_well_sample = np.zeros(len(self.samples), dtype=bool)
        if len(self._wells_set) > 0:
            lt_arr = self.samples[:, :2].astype(int)
            # vectorized membership (faster than loop for big N)
            # fallback: set lookup per row
            for i in range(len(self.samples)):
                l, t = int(lt_arr[i, 0]), int(lt_arr[i, 1])
                if (l, t) in self._wells_set:
                    self.is_well_sample[i] = True

        labeled = int(self.is_well_sample.sum())
        print(f"[REPORT] samples={len(self.samples)}, well_labeled={labeled} ({labeled / max(1, len(self.samples)) * 100:.2f}%)")
        if labeled == 0:
            print("[WARN] 没有井样本被标注：检查井映射或增大 --well_radius")

        # mod_bl may intentionally remain unset until the train/holdout split is
        # finalized. __getitem__ guards against access before it is built.

        # =========================
        # ✅ normalization stats
        # =========================
        self._norm_seed = int(norm_seed)
        self._norm_max_samples = int(norm_max_samples)
        self._norm_ready = False
        self.norm_scheme = str(norm_scheme)
        self.norm_std_floor = float(norm_std_floor)
        self.norm_gain_cap = float(norm_gain_cap)

        # init placeholders (will be overwritten)
        self.X_mean = None  # scheme A: [A, win]
        self.X_std = None  # scheme A: [A, win]
        self.Y_mean = None  # [3]
        self.Y_std = None  # [3]

        if not bool(defer_norm):
            self.recompute_norm_stats(
                train_indices=norm_indices,
                exclude_lt=norm_exclude_lt,
                max_samples=self._norm_max_samples,
                seed=self._norm_seed,
                verbose=True
            )
        else:
            print("[DATA][NORM] defer_norm=True: 请在 split 后调用 ds_all.recompute_norm_stats(train_indices=...)")

    # ✅ 2.5D patch 提取：返回 [A, line_ctx, win] 或 [2A, line_ctx, win]
    def _get_x_patch_25d(self, l, t, tau):
        h = self.win // 2
        hl = self.line_ctx // 2

        l_ids = np.clip(np.arange(l - hl, l + hl + 1), 0, self.L - 1)
        X = self.stack[l_ids, t, :, tau - h: tau + h + 1]  # [line_ctx, A_all, win]
        X = X[:, self.angles_idx, :]  # [line_ctx, A_sel, win]
        X = np.transpose(X, (1, 0, 2)).astype(np.float32)  # -> [A_sel, line_ctx, win]

        # =========================
        # ✅ NEW: center-diff features (highlight lateral local change)
        # =========================
        if getattr(self, "add_line_diff", False):
            Xc = X[:, hl, :]  # [A_sel, win]
            Xd = X - Xc[:, None, :]  # [A_sel, line_ctx, win]
            X = np.concatenate([X, Xd], axis=0)  # [2*A_sel, line_ctx, win]

        # R3-compatible depth coordinate: deterministic sampling index only.
        # It never reads Mod, PW3 labels, or blind-test preprocessing.
        # A global coordinate helps distinguish the shallow/deep background trends
        # that a translation-invariant CNN with global pooling cannot infer uniquely.
        if self.add_time_position:
            half_time = self.win // 2
            tau_seq = np.arange(int(tau) - half_time, int(tau) + half_time + 1, dtype=np.float32)
            pos = (2.0 * tau_seq / float(max(1, self.N - 1)) - 1.0)
            pos = np.broadcast_to(pos[None, None, :], (1, self.line_ctx, self.win)).copy()
            X = np.concatenate([X, pos], axis=0)
        return X

    def build_bandlimited_labels(self, allowed_lt=None, log_label="ALL_DATA"):
        """Build Gaussian low-frequency Mod trends only for permitted (line, trace) pairs.

        allowed_lt=None builds the full volume. A finite iterable builds only those
        traces and leaves all other locations zero-filled and inaccessible through
        the low-frequency-label getter. This supports a strict blind-well workflow.
        """
        from scipy.ndimage import gaussian_filter1d

        fcut = max(float(self._fdom_bl), 0.1)
        sigma_samples = math.sqrt(math.log(2.0)) / (
            2.0 * math.pi * fcut * float(self._dt_bl)
        )
        sigma_samples = float(np.clip(
            sigma_samples, 0.5, max(0.5, (self.N - 1) / 3.0)
        ))

        if allowed_lt is None:
            # This full-volume operation is only called during ordinary workflows
            # or after the final blind test has been unlocked.
            self.mod_bl = gaussian_filter1d(
                self.mod, sigma=sigma_samples, axis=-1,
                mode="reflect", truncate=3.0
            ).astype(np.float32)
            self._mod_bl_allowed_lt = None
            n_traces = int(self.L * self.T)
        else:
            allowed = sorted({
                (int(l), int(t)) for l, t in allowed_lt
                if 0 <= int(l) < self.L and 0 <= int(t) < self.T
            })
            if not allowed:
                raise RuntimeError("build_bandlimited_labels received no permitted (line, trace) pairs.")
            self.mod_bl = np.zeros_like(self.mod, dtype=np.float32)
            for l, t in allowed:
                self.mod_bl[l, t] = gaussian_filter1d(
                    self.mod[l, t], sigma=sigma_samples, axis=-1,
                    mode="reflect", truncate=3.0
                ).astype(np.float32)
            self._mod_bl_allowed_lt = set(allowed)
            n_traces = len(allowed)

        self._bl_sigma_samples = float(sigma_samples)
        self._bl_build_label = str(log_label)
        print(
            f"[DATA][LOWFREQ] built label={log_label}; traces={n_traces}; "
            f"cutoff={fcut:.2f} Hz; sigma={sigma_samples:.2f} samples.",
            flush=True
        )
        return self.mod_bl

    def set_label_visibility(self, allowed_lt=None):
        """Limit raw elastic labels returned by __getitem__ to allowed locations.

        This is a data-access firewall for training: non-well labels and the blind
        holdout are replaced by zeros in batches, not merely ignored by the loss.
        Call with None only after training to unlock final evaluation labels.
        """
        if allowed_lt is None:
            self._label_visibility_lt = None
        else:
            allowed = {
                (int(l), int(t)) for l, t in allowed_lt
                if 0 <= int(l) < self.L and 0 <= int(t) < self.T
            }
            if not allowed:
                raise RuntimeError("set_label_visibility received an empty allowed set.")
            self._label_visibility_lt = allowed
        n_allowed = "ALL" if self._label_visibility_lt is None else len(self._label_visibility_lt)
        print(f"[DATA][LABEL-FIREWALL] visible label locations={n_allowed}", flush=True)

    def recompute_norm_stats(self, train_indices=None, label_indices=None, exclude_lt=None,
                             max_samples=20000, seed=12345, verbose=True):
        """
        ✅ Scheme A（推荐）：按 角度×窗内时间位置 统计 mean/std
          - X_mean: [A, win]
          - X_std : [A, win]
        统计维度：对 (sample 维 + line_ctx 维) 求均值/方差
        """
        rng = np.random.default_rng(int(seed))

        all_idx = np.arange(len(self.samples), dtype=np.int64)

        # 1) base candidates
        if train_indices is None:
            cand = all_idx
            src = "ALL"
        else:
            cand = np.asarray(train_indices, dtype=np.int64).reshape(-1)
            cand = cand[(cand >= 0) & (cand < len(self.samples))]
            src = "TRAIN"

        if cand.size == 0:
            raise RuntimeError("[DATA][NORM] empty candidate indices for norm stats")

        # 2) exclude by (l,t)
        if exclude_lt is not None:
            ex = set((int(a), int(b)) for (a, b) in exclude_lt)
            if len(ex) > 0:
                lt_cand = self.samples[cand, :2].astype(int)
                keep_mask = np.array([(int(l), int(t)) not in ex for (l, t) in lt_cand], dtype=bool)
                cand2 = cand[keep_mask]
                if cand2.size > 0:
                    cand = cand2
                else:
                    print("[DATA][NORM][WARN] exclude_lt removed all candidates; fallback to unexcluded candidates.")

        # 3) X statistics use all permitted training seismic samples. Label statistics
        #    are computed separately from label_indices (training wells only in sparse-well mode).
        ns = min(int(max_samples), int(cand.size))
        pick_x = cand if cand.size <= ns else cand[rng.choice(cand.size, size=ns, replace=False)]

        if label_indices is None:
            cand_y = cand.copy()
            label_src = src
        else:
            cand_y = np.asarray(label_indices, dtype=np.int64).reshape(-1)
            cand_y = cand_y[(cand_y >= 0) & (cand_y < len(self.samples))]
            label_src = "TRAIN_WELL_LABELS"
            if exclude_lt is not None:
                ex = set((int(a), int(b)) for (a, b) in exclude_lt)
                if ex:
                    lt_y = self.samples[cand_y, :2].astype(int)
                    keep_y = np.array([(int(l), int(t)) not in ex for l, t in lt_y], dtype=bool)
                    cand_y = cand_y[keep_y]
        if cand_y.size == 0:
            raise RuntimeError("[DATA][NORM] no permitted label_indices; Y statistics must come from training wells.")
        ns_y = min(int(max_samples), int(cand_y.size))
        pick_y = cand_y if cand_y.size <= ns_y else cand_y[rng.choice(cand_y.size, size=ns_y, replace=False)]

        # 4) gather seismic X from train samples only
        Xs = []
        for i in pick_x:
            l, t, tau = self.samples[int(i)]
            Xs.append(self._get_x_patch_25d(int(l), int(t), int(tau)))  # [A, line_ctx, win]
        Xc = np.stack(Xs, 0).astype(np.float32)  # [ns, A, line_ctx, win]

        # 5) gather elastic labels ONLY from label_indices (training wells)
        Ys = []
        h = self.win // 2
        for i in pick_y:
            l, t, tau = self.samples[int(i)]
            y_seq = self.mod[int(l), int(t), self.props_idx, tau - h: tau + h + 1]
            Ys.append(np.transpose(y_seq, (1, 0)))
        Yc = np.stack(Ys, 0).astype(np.float32)  # [ns_y, win, 3]

        # -----------------------------
        # ✅ X stats: Scheme A (A × win)
        #   mean/std over (ns, line_ctx)
        # -----------------------------
        if getattr(self, "norm_scheme", "angle_time") in ("angle_time", "Axt", "A_win"):
            # Xc: [ns, A, line_ctx, win]
            # mean over ns(0) & line_ctx(2) -> [A, win]
            X_mean = Xc.mean(axis=(0, 2))
            X_std = Xc.std(axis=(0, 2))
        else:
            # fallback：旧版（仅按角度）
            # mean/std over ns(0), line_ctx(2), win(3) -> [A]
            X_mean = Xc.mean(axis=(0, 2, 3))
            X_std = Xc.std(axis=(0, 2, 3))

        # -----------------------------
        # ✅ 防爆：std_floor + gain_cap
        #   gain = 1/std ≤ gain_cap  => std ≥ 1/gain_cap
        # -----------------------------
        std_floor = float(getattr(self, "norm_std_floor", 1e-3))
        gain_cap = float(getattr(self, "norm_gain_cap", 20.0))
        std_min_by_gain = 1.0 / max(gain_cap, 1e-6)
        std_min = max(std_floor, std_min_by_gain)

        X_std = np.maximum(X_std, std_min).astype(np.float32)
        X_mean = X_mean.astype(np.float32)

        # -----------------------------
        # ✅ Y stats（保持不变：按通道）
        # -----------------------------
        self.Y_mean = Yc.mean(axis=(0, 1))  # (3,), training-well labels only when label_indices is supplied
        self.Y_std = Yc.std(axis=(0, 1))
        self.Y_std = np.maximum(self.Y_std, 1e-6).astype(np.float32)

        self.X_mean = X_mean
        self.X_std = X_std
        self._norm_ready = True

        if self.Y_std[2] < 1e-6:
            print("[WARN] RHOB 通道近似常数/全零，请确认 Mod 第3通道是否正确。")

        if verbose:
            if self.X_mean.ndim == 2:
                print(f"[DATA][NORM] Scheme-A angle×time: X_mean/std shape={self.X_mean.shape} (A,win) "
                      f"X from {src}: ns={ns}; Y from {label_src}: ns_y={ns_y}; line_ctx={self.line_ctx}, win={self.win}")
            else:
                print(f"[DATA][NORM] Fallback angle-only: X_mean/std shape={self.X_mean.shape} (A,) "
                      f"X from {src}: ns={ns}; Y from {label_src}: ns_y={ns_y}; line_ctx={self.line_ctx}, win={self.win}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if not self._norm_ready:
            raise RuntimeError("[DATA][NORM] norm stats not ready. "
                               "Use defer_norm=False or call ds.recompute_norm_stats(train_indices=...) after split.")

        l, t, tau = self.samples[idx]

        # ---- 2.5D 地震窗口 ----
        X = self._get_x_patch_25d(int(l), int(t), int(tau))  # [A, line_ctx, win]

        # ✅ Scheme A：按 (A, win) 标准化，line_ctx 维广播
        if self.X_mean.ndim == 2:
            # X_mean/std: [A, win]
            Xn = (X - self.X_mean[:, None, :]) / self.X_std[:, None, :]
        else:
            # fallback：角度-only
            Xn = (X - self.X_mean[:, None, None]) / self.X_std[:, None, None]

        Xn = torch.from_numpy(Xn.astype(np.float32)).float()

        # ---- sequence labels (win,3): training-time label firewall ----
        h = self.win // 2
        label_visible = (
            self._label_visibility_lt is None
            or (int(l), int(t)) in self._label_visibility_lt
        )
        if label_visible:
            y = self.mod[int(l), int(t), self.props_idx, tau - h: tau + h + 1]
            y = np.transpose(y, (1, 0))
            yn = (y - self.Y_mean[None, :]) / self.Y_std[None, :]
        else:
            # Non-training-well and blind-holdout labels are not exposed to batches.
            yn = np.zeros((self.win, len(self.props_idx)), dtype=np.float32)
        yn = torch.from_numpy(np.asarray(yn, dtype=np.float32)).float()

        # ---- band-limited labels (win,3), available only at permitted traces ----
        if self.mod_bl is None:
            raise RuntimeError("mod_bl has not been built; call build_bandlimited_labels after the split.")
        bl_visible = (
            self._mod_bl_allowed_lt is None
            or (int(l), int(t)) in self._mod_bl_allowed_lt
        )
        if label_visible and bl_visible:
            y_bl = self.mod_bl[int(l), int(t), self.props_idx, tau - h: tau + h + 1]
            y_bl = np.transpose(y_bl, (1, 0))
            y_bl_n = (y_bl - self.Y_mean[None, :]) / self.Y_std[None, :]
        else:
            y_bl_n = np.zeros((self.win, len(self.props_idx)), dtype=np.float32)
        y_bl_n = torch.from_numpy(np.asarray(y_bl_n, dtype=np.float32)).float()

        meta = (int(l), int(t), int(tau), bool(self.is_well_sample[idx]))
        return Xn, yn, y_bl_n, meta

    def denormalize_y(self, y_norm):
        if torch.is_tensor(y_norm):
            Ym = torch.as_tensor(self.Y_mean, dtype=y_norm.dtype, device=y_norm.device)
            Ys = torch.as_tensor(self.Y_std,  dtype=y_norm.dtype, device=y_norm.device)
            return y_norm * Ys + Ym
        else:
            return y_norm * self.Y_std + self.Y_mean

class FullGridDatasetForSection(Dataset):
    """
    在 dataset 侧补齐 full-grid 的 (l,t,tau)，保证 __getitem__ 真正能取到每个网格点的 X/y。
    - 复用 base_ds 的 _get_x_patch_25d / mod / mod_bl / 归一化参数
    - 自己维护 samples / is_well_sample，避免索引错乱
    """
    def __init__(self, base_ds, samples_full, is_well_full=None):
        self.base = base_ds
        self.samples = np.asarray(samples_full, dtype=int)  # [M,3]

        if is_well_full is None:
            self.is_well_sample = np.zeros((len(self.samples),), dtype=bool)
        else:
            self.is_well_sample = np.asarray(is_well_full, dtype=bool)
            assert len(self.is_well_sample) == len(self.samples)

        # 复用 base_ds 的必要属性（让 __getitem__ 同逻辑）
        # 注意：这里不深拷贝大数组，只引用
        self._norm_ready = getattr(base_ds, "_norm_ready", True)

        self.X_mean = base_ds.X_mean
        self.X_std = base_ds.X_std
        self.Y_mean = base_ds.Y_mean
        self.Y_std = base_ds.Y_std

        self.win = base_ds.win
        self.line_ctx = base_ds.line_ctx
        self.angles_idx = base_ds.angles_idx
        self.add_line_diff = getattr(base_ds, "add_line_diff", False)
        self.time_stride = getattr(base_ds, "time_stride", 1)

        self.L = base_ds.L
        self.T = base_ds.T
        self.A = base_ds.A
        self.N = base_ds.N

        self.mod = base_ds.mod
        self.mod_bl = base_ds.mod_bl
        self.props_idx = base_ds.props_idx

        # 复用 base_ds 的 patch 提取函数
        self._get_x_patch_25d = base_ds._get_x_patch_25d

    def __len__(self):
        return int(self.samples.shape[0])

    def __getitem__(self, idx):
        if not self._norm_ready:
            raise RuntimeError("[DATA][NORM] norm stats not ready.")

        l, t, tau = self.samples[idx]

        # ---- 2.5D 地震窗口 ----
        X = self._get_x_patch_25d(int(l), int(t), int(tau))  # [A, line_ctx, win]

        # ✅ Scheme A：按 (A, win) 标准化，line_ctx 维广播
        if self.X_mean.ndim == 2:
            Xn = (X - self.X_mean[:, None, :]) / self.X_std[:, None, :]
        else:
            Xn = (X - self.X_mean[:, None, None]) / self.X_std[:, None, None]

        Xn = torch.from_numpy(Xn.astype(np.float32)).float()

        # ---- sequence 标签（win,3） ----
        h = self.win // 2

        # (3, win)
        y = self.mod[int(l), int(t), self.props_idx, tau - h: tau + h + 1]
        y = np.transpose(y, (1, 0))  # → (win,3)

        # normalize（broadcast）
        yn = (y - self.Y_mean[None, :]) / self.Y_std[None, :]
        yn = torch.from_numpy(yn.astype(np.float32)).float()

        # ---- 带限标签（win,3）----
        y_bl = self.mod_bl[int(l), int(t), self.props_idx, tau - h: tau + h + 1]
        y_bl = np.transpose(y_bl, (1, 0))  # (win,3)

        y_bl_n = (y_bl - self.Y_mean[None, :]) / self.Y_std[None, :]
        y_bl_n = torch.from_numpy(y_bl_n.astype(np.float32)).float()

        meta = (int(l), int(t), int(tau), bool(self.is_well_sample[idx]))
        return Xn, yn, y_bl_n, meta

    def denormalize_y(self, y_norm):
        if torch.is_tensor(y_norm):
            Ym = torch.as_tensor(self.Y_mean, dtype=y_norm.dtype, device=y_norm.device)
            Ys = torch.as_tensor(self.Y_std,  dtype=y_norm.dtype, device=y_norm.device)
            return y_norm * Ys + Ym
        else:
            return y_norm * self.Y_std + self.Y_mean

# ====================== Model ======================

class DepthwiseTemporalConv(nn.Module):
    """
    把输入 (B, A*W) 视为 (B, A, W)，做两层 depthwise 1D conv（第二层 dilation=2）并短残差，
    最后再展平回 (B, A*W)。A: 角度数；W: 窗长
    """
    def __init__(self, n_angles: int, win: int, kernel_size: int = 9):
        super().__init__()
        pad1 = kernel_size // 2
        # 每个角度独立卷积
        self.conv1 = nn.Conv1d(n_angles, n_angles, kernel_size=kernel_size,
                               padding=pad1, groups=n_angles, bias=True)
        # 膨胀卷积，进一步扩大感受野，缓解“滞后”
        self.conv2 = nn.Conv1d(n_angles, n_angles, kernel_size=5,
                               padding=4, dilation=2, groups=n_angles, bias=True)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        nn.init.zeros_(self.conv2.bias)

        self.n_angles = n_angles
        self.win = win
        self.act = nn.GELU()

    def forward(self, x_flat):
        B = x_flat.size(0)
        x = x_flat.view(B, self.n_angles, self.win)       # (B, A, W)
        y = self.act(self.conv1(x))
        y = self.act(self.conv2(y)) + y                   # 短残差
        return y.reshape(B, self.n_angles * self.win)     # 回到 (B, A*W)

class CNNEncoder1D(nn.Module):
    """
    简单 1D-CNN 编码器：
    输入 X: [B, A, win]，输出一个 feature 向量 h: [B, feat_dim]
    """
    def __init__(self, n_angles: int, win: int, feat_dim: int = 256):
        super().__init__()
        self.n_angles = n_angles
        self.win = win

        # 你可以按需要调通道数 / kernel_size
        self.conv1 = nn.Conv1d(n_angles, 64, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=5, padding=2)

        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # 全局平均池化 + 线性映射到 feat_dim
        # 池化 3 次，下采样 2^3=8 倍，长度约 win/8
        self.proj = nn.Linear(128, feat_dim)

    def forward(self, X_flat: torch.Tensor) -> torch.Tensor:
        """
        X_flat: [B, A*win]
        """
        B = X_flat.size(0)
        A = self.n_angles
        W = self.win
        x = X_flat.view(B, A, W)        # -> [B, A, win]

        x = self.pool(self.act(self.conv1(x)))   # [B,64,L1]
        x = self.pool(self.act(self.conv2(x)))   # [B,128,L2]
        x = self.pool(self.act(self.conv3(x)))   # [B,128,L3]

        # 沿 time 维做全局平均池化 -> [B,128]
        x = x.mean(dim=-1)
        h = self.proj(x)                        # [B, feat_dim]
        return h

class CNNEncoder2D25D(nn.Module):
    """
    2.5D 2D-CNN 编码器：
    输入 X: [B, C_in, line_ctx, win]
    """
    def __init__(self, in_ch: int, line_ctx: int, win: int, feat_dim: int = 256):
        super().__init__()
        self.in_ch = int(in_ch)
        self.line_ctx = int(line_ctx)
        self.win = int(win)

        self.conv1 = nn.Conv2d(self.in_ch, 32, kernel_size=(3, 7), padding=(1, 3))
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2))
        self.conv3 = nn.Conv2d(64, 128, kernel_size=(3, 5), padding=(1, 2))

        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))  # only time
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(128, feat_dim)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.dim() == 4:
            x = X
        elif X.dim() == 3:
            x = X.unsqueeze(2)
        elif X.dim() == 2:
            B = X.size(0)
            if X.size(1) == self.in_ch * self.win:
                x = X.view(B, self.in_ch, 1, self.win)
            elif X.size(1) == self.in_ch * self.line_ctx * self.win:
                x = X.view(B, self.in_ch, self.line_ctx, self.win)
            else:
                raise RuntimeError(f"[CNNEncoder2D25D] Unexpected flat dim: {X.size(1)}")
        else:
            raise RuntimeError(f"[CNNEncoder2D25D] unexpected X.dim={X.dim()}")

        if not getattr(self, "_dbg_printed", False):
            print(f"[DBG][Enc2D] X.shape={tuple(X.shape)} -> x.shape={tuple(x.shape)} (in_ch={self.in_ch})")
            self._dbg_printed = True

        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = self.pool(self.act(self.conv3(x)))

        x = self.gap(x).flatten(1)
        h = self.proj(x)
        return h


class SmallBNNHeadSeqMVT(nn.Module):
    """
    输出：
      mu:          (B, win, 3)，由 K 个候选均值经 softmax gate 融合得到
      chol_params: (B, win, 6)，融合均值对应的一套完整 3×3 Student-t 尺度矩阵 Cholesky 因子

    统计含义：门控均值融合 + 单个联合多元 Student-t；不是显式多峰混合密度。
      kl:          scalar tensor
      extra: dict
        - mu_comp:     (B, win, K, 3)，候选均值/专家输出
        - gate_logits: (B, win, K)
        - gate:        (B, win, K)

    注意：这里是“门控均值融合 + 单个联合 Student-t 概率模型”，不是 K 个
    Student-t 密度的概率混合，也不应在论文中称为显式多峰混合分布。
    """
    def __init__(self,
                 in_dim: int,
                 hidden: int,
                 win: int,
                 out_dim: int = 3,
                 bayes: bool = True,
                 n_comp: int = 3):
        super().__init__()
        assert out_dim == 3, "当前实现固定针对 3 参数 (VP, VS, RHOB)"
        self.bayes = bool(bayes)
        self.out_dim = int(out_dim)
        self.win = int(win)
        self.n_comp = int(n_comp)

        mu_comp_dim = self.win * self.n_comp * self.out_dim   # win * K * 3
        gate_dim = self.win * self.n_comp                     # win * K
        chol_dim = self.win * 6                               # win * 6

        if self.bayes and LinearReparameterization is not None:
            self.fc1 = LinearReparameterization(in_dim, hidden)
            self.fc_mu_comp = LinearReparameterization(hidden, mu_comp_dim)
            self.fc_gate = LinearReparameterization(hidden, gate_dim)
            self.fc_chol = LinearReparameterization(hidden, chol_dim)
        else:
            self.fc1 = nn.Linear(in_dim, hidden)
            self.fc_mu_comp = nn.Linear(hidden, mu_comp_dim)
            self.fc_gate = nn.Linear(hidden, gate_dim)
            self.fc_chol = nn.Linear(hidden, chol_dim)

        self._initialize_cholesky_branch(initial_scale=0.5)

    def _initialize_cholesky_branch(self, initial_scale: float = 0.5):
        """Initialize the full-covariance scale branch conservatively."""
        initial_scale = max(float(initial_scale), 1e-4)
        diag_raw = math.log(math.expm1(initial_scale))
        with torch.no_grad():
            weight = getattr(self.fc_chol, "weight", None)
            if weight is None:
                weight = getattr(self.fc_chol, "mu_weight", None)
            if torch.is_tensor(weight):
                weight.zero_()
            bias = getattr(self.fc_chol, "bias", None)
            if bias is None:
                bias = getattr(self.fc_chol, "mu_bias", None)
            if torch.is_tensor(bias):
                bias_view = bias.view(self.win, 6)
                bias_view.zero_()
                bias_view[:, 0] = diag_raw
                bias_view[:, 2] = diag_raw
                bias_view[:, 5] = diag_raw
            for name in ("rho_weight", "rho_bias"):
                rho = getattr(self.fc_chol, name, None)
                if torch.is_tensor(rho):
                    rho.fill_(-6.0)

    def forward(self, h: torch.Tensor, return_kl: bool = True):
        kl_total = 0.0

        # -----------------------------
        # shared hidden
        # -----------------------------
        if self.bayes and isinstance(self.fc1, LinearReparameterization):
            h, kl1 = self.fc1(h)
            kl_total = kl_total + kl1
        else:
            h = self.fc1(h)

        h = torch.relu(h)

        # -----------------------------
        # Gated candidate-mean fusion + one full-covariance Student-t head.
        # -----------------------------
        if self.bayes and isinstance(self.fc_mu_comp, LinearReparameterization):
            mu_comp_raw, kl_mu = self.fc_mu_comp(h)
            gate_logits_raw, kl_gate = self.fc_gate(h)
            chol_params, kl_ch = self.fc_chol(h)
            kl_total = kl_total + kl_mu + kl_gate + kl_ch
        else:
            mu_comp_raw = self.fc_mu_comp(h)
            gate_logits_raw = self.fc_gate(h)
            chol_params = self.fc_chol(h)

        B = h.shape[0]

        # [B, win, K, 3]
        mu_comp = mu_comp_raw.view(B, self.win, self.n_comp, self.out_dim)

        # [B, win, K]
        gate_logits = gate_logits_raw.view(B, self.win, self.n_comp)
        gate = torch.softmax(gate_logits, dim=-1)

        # Fused mean: [B, win, 3]. The likelihood below is one Student-t density.
        mu = torch.sum(mu_comp * gate.unsqueeze(-1), dim=2)

        # [B, win, 6]
        chol_params = chol_params.view(B, self.win, 6)

        if not return_kl:
            return mu, chol_params, None, {
                "mu_comp": mu_comp,
                "gate_logits": gate_logits,
                "gate": gate,
                "distribution_semantics": "gated_mean_single_multivariate_student_t",
            }

        if not torch.is_tensor(kl_total):
            kl_total = torch.as_tensor(kl_total, device=mu.device, dtype=mu.dtype)

        extra = {
            "mu_comp": mu_comp,
            "gate_logits": gate_logits,
            "gate": gate,
            "distribution_semantics": "gated_mean_single_multivariate_student_t",
        }
        return mu, chol_params, kl_total, extra

class AttrNet25D(nn.Module):
    def __init__(self,
                 n_angles: int,
                 win: int,
                 line_ctx: int = 1,
                 in_ch: int = None,
                 feat_dim: int = 256,
                 hidden: int = 256,
                 out_dim: int = 3,
                 bayes: bool = True,
                 hetero: bool = True,
                 n_comp: int = 3):
        super().__init__()
        self.n_angles = int(n_angles)
        self.win = int(win)
        self.line_ctx = int(line_ctx)

        self.in_ch = int(in_ch) if (in_ch is not None) else self.n_angles

        self._dbg_i = 0
        self.encoder = CNNEncoder2D25D(
            in_ch=self.in_ch,
            line_ctx=self.line_ctx,
            win=self.win,
            feat_dim=feat_dim
        )
        self.head = SmallBNNHeadSeqMVT(
            in_dim=feat_dim,
            hidden=hidden,
            win=self.win,
            out_dim=out_dim,
            bayes=bayes,
            n_comp=n_comp,
        )

    def forward(self, X: torch.Tensor, return_kl: bool = True):
        if X.dim() == 4:
            x = X
        elif X.dim() == 3:
            x = X.unsqueeze(2)
        elif X.dim() == 2:
            B = X.size(0)
            if X.size(1) == self.n_angles * self.win:
                x = X.view(B, self.n_angles, 1, self.win)
            elif X.size(1) == self.n_angles * self.line_ctx * self.win:
                x = X.view(B, self.n_angles, self.line_ctx, self.win)
            else:
                raise RuntimeError(f"[AttrNet25D] Unexpected flat dim: {X.size(1)}")
        else:
            raise RuntimeError(f"[AttrNet25D] Unexpected X.dim={X.dim()}")

        self._dbg_i = getattr(self, "_dbg_i", 0) + 1
        if self._dbg_i % 200 == 1:
            print(f"[DBG][AttrNet25D] step={self._dbg_i} X.shape={tuple(X.shape)} -> x.shape={tuple(x.shape)}")

        h = self.encoder(x)

        out = self.head(h, return_kl=return_kl)
        if isinstance(out, (tuple, list)) and len(out) == 4:
            mu, chol_params, kl, extra = out
            return mu, chol_params, kl, extra
        else:
            mu, chol_params, kl = out
            return mu, chol_params, kl


class BNNVAIMPhysics(nn.Module):
    def __init__(self, attr_net: nn.Module,
                 physics_model: nn.Module,
                 denormalize_fn=None,
                 n_angles: int = 3,
                 win: int = 128,
                 x_mean=None,
                 x_std=None):
        super().__init__()
        self.inv_net = attr_net
        self.fwd_net = None
        self.physics_model = physics_model
        self.denormalize_fn = denormalize_fn
        self._n_angles = int(n_angles)
        self._win = int(win)
        if x_mean is None:
            self.register_buffer("_x_mean", None)
        else:
            self.register_buffer("_x_mean", torch.as_tensor(x_mean, dtype=torch.float32))
        if x_std is None:
            self.register_buffer("_x_std", None)
        else:
            self.register_buffer("_x_std", torch.as_tensor(x_std, dtype=torch.float32))

    def forward(self, X: torch.Tensor, return_kl: bool = True):
        out = self.inv_net(X, return_kl=return_kl)

        extra = None
        if isinstance(out, (tuple, list)) and len(out) >= 4:
            mu_attr, chol_params, kl, extra = out[:4]
        elif isinstance(out, (tuple, list)) and len(out) >= 3:
            mu_attr, chol_params, kl = out[:3]
        else:
            raise RuntimeError(
                f"[BNNVAIMPhysics] Unexpected inv_net output type={type(out)} "
                f"len={len(out) if isinstance(out, (tuple, list)) else 'NA'}"
            )

        props_phys = self.denormalize_fn(mu_attr) if self.denormalize_fn is not None else mu_attr
        # The Aki-Richards operator needs adjacent samples; do not flatten the sequence.
        d_rec_phys = self.physics_model(props_phys)

        # recon loss compares against X, which is already normalized using train-only stats.
        d_rec = d_rec_phys
        if self._x_mean is not None and self._x_std is not None:
            xm = self._x_mean.to(device=d_rec_phys.device, dtype=d_rec_phys.dtype)
            xs = self._x_std.to(device=d_rec_phys.device, dtype=d_rec_phys.dtype).clamp_min(1e-6)
            A = min(self._n_angles, int(d_rec_phys.shape[-1]))
            W = min(int(d_rec_phys.shape[1]), self._win)
            if xm.dim() == 2 and xs.dim() == 2:
                A = min(A, int(xm.shape[0]), int(xs.shape[0]))
                W = min(W, int(xm.shape[1]), int(xs.shape[1]))
                mu = xm[:A, :W].transpose(0, 1).unsqueeze(0)
                sd = xs[:A, :W].transpose(0, 1).unsqueeze(0)
                d_rec = (d_rec_phys[:, :W, :A] - mu) / sd
            elif xm.dim() == 1 and xs.dim() == 1:
                A = min(A, int(xm.numel()), int(xs.numel()))
                d_rec = (d_rec_phys[:, :W, :A] - xm[:A].view(1, 1, -1)) / xs[:A].clamp_min(1e-6).view(1, 1, -1)
            else:
                raise RuntimeError(
                    f"[BNNVAIMPhysics] unexpected X statistics: mean={tuple(xm.shape)}, std={tuple(xs.shape)}"
                )

        if extra is None:
            return mu_attr, chol_params, d_rec, kl
        return mu_attr, chol_params, d_rec, kl, extra

# ====================== Sampler & collate ======================

import numpy as np
from torch.utils.data import Sampler, Subset


class WellBalancedBatchSampler(Sampler):
    """
    保证每批至少含 min_well 个井样本（井样本不足时尽力而为）

    ✅ trace-block 采样（纵向 tau 连续）
    - trace_index_table: dict[(l,t)] -> [global idx...]，且已按 tau 排序
    - trace_block: 每个 trace 一次取多少个 tau 点
    - prefer_consecutive: True 时取连续 tau 块

    ✅ line-block 采样（横向 line 连续）
    - line_index_table: dict[(t,tau)] -> [global idx...]，且已按 l 排序
    - line_block: 每次从同一个 (t,tau) 取多少个相邻 l
    - line_quota: 每个 batch 里用于 line-block 的比例(0~1)，建议 0.2~0.4（有 patch 时更低）
    - prefer_line_consecutive: True 时取连续 l 块

    ✅ NEW: 2D patch 注入（line × tau 成片）
    - samples_full: ds.samples，要求 samples_full[global_idx] -> (l,t,tau)
    - grid_index_table: dict[(l,t,tau)] -> global_idx（可不传，传 samples_full 即自动建）
    - patch_line_block / patch_tau_block / patch_tau_stride
    - patch_quota: 每个 batch 预留给 patch 的比例（建议 0.4~0.6）
    - patch_min_keep: patch 命中点太少则丢弃（避免空 patch）
    """

    def __init__(self,
                 subset: Subset,
                 is_well_full: np.ndarray,
                 batch_size: int,
                 min_well: int = 4,
                 seed: int = 1234,
                 drop_last: bool = False,
                 nonwell_weight_table: dict | None = None,

                 # --- trace-block ---
                 trace_index_table: dict | None = None,
                 trace_block: int = 1,
                 prefer_consecutive: bool = True,

                 # --- line-block ---
                 line_index_table: dict | None = None,
                 line_block: int = 16,
                 line_quota: float = 0.7,              # 建议 0.2~0.4；0=关闭
                 prefer_line_consecutive: bool = True,

                 # --- ✅ NEW: 2D patch (line × tau) ---
                 samples_full=None,                    # ds.samples
                 grid_index_table: dict | None = None, # dict[(l,t,tau)]->global_idx
                 patch_line_block: int = 16,
                 patch_tau_block: int = 8,
                 patch_tau_stride: int = 1,
                 patch_quota: float = 0.0,             # 0=关闭，建议 0.4~0.6
                 patch_min_keep: int = 32,             # patch 至少命中多少点才算有效

                 # debug
                 debug_every: int = 0,
                 debug_first: int = 3):

        self.debug_every = int(debug_every)
        self.debug_first = int(debug_first)

        self.indices = np.array(subset.indices, dtype=np.int64)
        wflags = np.asarray(is_well_full).astype(bool)

        self.wflags_full = wflags
        self.well_idx = self.indices[wflags[self.indices]]
        self.non_idx  = self.indices[~wflags[self.indices]]

        self.bs = int(batch_size)
        self.min_well = int(min_well)
        self.drop_last = bool(drop_last)

        self.nonwell_weight_table = nonwell_weight_table

        self.seed = int(seed)
        self._epoch = 0

        # =============== trace-block ===============
        self.trace_index_table = trace_index_table
        self.trace_block = max(1, int(trace_block))
        self.prefer_consecutive = bool(prefer_consecutive)
        self._use_trace_block = (self.trace_index_table is not None) and (self.trace_block > 1)

        self.well_traces = []
        self.non_traces = []
        self.non_trace_weights = None

        if self._use_trace_block:
            trace_keys = list(self.trace_index_table.keys())
            for k in trace_keys:
                idxs = self.trace_index_table[k]
                if len(idxs) == 0:
                    continue
                is_well_trace = bool(wflags[np.asarray(idxs, dtype=np.int64)].any())
                if is_well_trace:
                    self.well_traces.append(k)
                else:
                    self.non_traces.append(k)

            if self.nonwell_weight_table is not None and len(self.non_traces) > 0:
                tw = []
                for k in self.non_traces:
                    idxs = self.trace_index_table[k]
                    ww = [float(self.nonwell_weight_table.get(int(i), 1.0)) for i in idxs]
                    tw.append(float(np.mean(ww)) if len(ww) > 0 else 1.0)
                tw = np.asarray(tw, dtype=np.float64)
                tw = tw / (tw.sum() + 1e-12)
                self.non_trace_weights = tw

            if len(self.well_traces) == 0:
                print("[WARN][Sampler] trace_block enabled but found 0 well traces in table. min_well may be weak.")
            print(f"[Sampler] trace_block enabled: trace_block={self.trace_block}, "
                  f"well_traces={len(self.well_traces)}, non_traces={len(self.non_traces)}")

        # =============== line-block ===============
        self.line_index_table = line_index_table
        self.line_block = int(line_block)
        self.line_quota = float(line_quota)
        self.prefer_line_consecutive = bool(prefer_line_consecutive)

        self._use_line_block = (self.line_index_table is not None) and (self.line_block > 1) and (self.line_quota > 0.0)
        self.line_keys = list(self.line_index_table.keys()) if (self.line_index_table is not None) else []

        if self._use_line_block:
            print(f"[Sampler] line_block enabled: line_block={self.line_block}, keys={len(self.line_keys)}, "
                  f"quota={self.line_quota:.2f}")

        # =============== ✅ 2D patch ===============
        self.samples_full = samples_full
        self.grid_index_table = grid_index_table

        self.patch_line_block = int(patch_line_block)
        self.patch_tau_block = int(patch_tau_block)
        self.patch_tau_stride = max(1, int(patch_tau_stride))
        self.patch_quota = float(patch_quota)
        self.patch_min_keep = int(patch_min_keep)

        self._use_patch = (self.patch_quota > 0.0) and (self.patch_line_block > 1) and (self.patch_tau_block > 1)

        # 若未给 grid_index_table，但给了 samples_full：自动为 subset 建映射
        self._lmin = self._lmax = None
        self._taumin = self._taumax = None
        self._tmin = self._tmax = None

        if self._use_patch:
            if self.samples_full is None:
                print("[WARN][Sampler] patch_quota>0 but samples_full is None, disable patch.")
                self._use_patch = False

        if self._use_patch:
            if self.grid_index_table is None:
                # 自动建 subset 映射（只针对 subset indices，避免全量）
                g = {}
                lvals, tvals, tauvals = [], [], []
                for gi in self.indices:
                    l, t, tau = self.samples_full[int(gi)]
                    l = int(l); t = int(t); tau = int(tau)
                    g[(l, t, tau)] = int(gi)
                    lvals.append(l); tvals.append(t); tauvals.append(tau)
                self.grid_index_table = g
                if len(lvals) > 0:
                    self._lmin, self._lmax = int(min(lvals)), int(max(lvals))
                    self._tmin, self._tmax = int(min(tvals)), int(max(tvals))
                    self._taumin, self._taumax = int(min(tauvals)), int(max(tauvals))
            else:
                # 尝试估计范围（可选）
                try:
                    keys = list(self.grid_index_table.keys())
                    if len(keys) > 0:
                        lvals = [k[0] for k in keys]
                        tvals = [k[1] for k in keys]
                        tauvals = [k[2] for k in keys]
                        self._lmin, self._lmax = int(min(lvals)), int(max(lvals))
                        self._tmin, self._tmax = int(min(tvals)), int(max(tvals))
                        self._taumin, self._taumax = int(min(tauvals)), int(max(tauvals))
                except Exception:
                    pass

            print(f"[Sampler] 2D patch enabled: line×tau=({self.patch_line_block}×{self.patch_tau_block}), "
                  f"stride={self.patch_tau_stride}, quota={self.patch_quota:.2f}, "
                  f"grid={len(self.grid_index_table) if self.grid_index_table is not None else 0}")

        # =============== 原始告警 ===============
        if len(self.well_idx) == 0:
            print("[WARN][Sampler] 训练集中没有井样本，min_well 约束无效。")
        elif len(self.well_idx) < self.min_well:
            print(f"[WARN][Sampler] 井样本总数 nW={len(self.well_idx)} < min_well={self.min_well}，"
                  f"无法保证每批至少 {self.min_well} 个井样本（只能做到每批最多 {len(self.well_idx)}）。")

    def __len__(self):
        total = len(self.indices)
        if self.drop_last:
            return total // self.bs
        return (total + self.bs - 1) // self.bs

    # ------------------ helpers ------------------

    def _take_block_from_trace(self, trace_key, k, rng):
        idxs = self.trace_index_table.get(trace_key, [])
        n = len(idxs)
        if n <= 0 or k <= 0:
            return []
        k = int(min(k, n))
        if n == k:
            return list(idxs)
        if self.prefer_consecutive:
            s = int(rng.integers(0, n - k + 1))
            return list(idxs[s:s + k])
        else:
            pick = rng.choice(n, size=k, replace=False)
            pick = sorted([idxs[i] for i in pick])
            return pick

    def _take_block_from_line(self, key_tt, k, rng):
        """key_tt = (t, tau)，idxs 已按 l 排序"""
        idxs = self.line_index_table.get(key_tt, [])
        n = len(idxs)
        if n <= 0 or k <= 0:
            return []
        k = int(min(k, n))
        if n == k:
            return list(idxs)
        if self.prefer_line_consecutive:
            s = int(rng.integers(0, n - k + 1))
            return list(idxs[s:s + k])
        else:
            pick = rng.choice(n, size=k, replace=False)
            pick = sorted([idxs[i] for i in pick])
            return pick

    def _take_2d_patch(self, l_center: int, t0: int, tau_center: int):
        """
        以 (l_center,t0,tau_center) 为中心，取 line×tau patch（按 stride）
        返回 global idx list（只返回 table 中存在的点）
        """
        if self.grid_index_table is None:
            return []

        half_l = self.patch_line_block // 2
        half_tau = self.patch_tau_block // 2

        # line 范围（尽量对称）
        l_start = int(l_center - half_l)
        ls = [l_start + i for i in range(self.patch_line_block)]

        # tau 范围（按 stride）
        tau_start = int(tau_center - half_tau * self.patch_tau_stride)
        taus = [tau_start + i * self.patch_tau_stride for i in range(self.patch_tau_block)]

        # 若估计过范围，则做轻度裁剪，提升命中率
        if self._lmin is not None:
            ls = [l for l in ls if (self._lmin <= l <= self._lmax)]
        if self._taumin is not None:
            taus = [tau for tau in taus if (self._taumin <= tau <= self._taumax)]
        if self._tmin is not None:
            if not (self._tmin <= t0 <= self._tmax):
                return []

        out = []
        grid = self.grid_index_table
        for tau in taus:
            for l in ls:
                gi = grid.get((int(l), int(t0), int(tau)), None)
                if gi is not None:
                    out.append(int(gi))
        return out

    # ------------------ iterator ------------------
    def __iter__(self):
        self._epoch += 1
        rng = np.random.default_rng(self.seed + self._epoch)

        total = len(self.indices)
        n_batches = len(self)

        # =========================================================
        # trace-block 分支
        # =========================================================
        if self._use_trace_block:
            well_traces = list(self.well_traces)
            non_traces = list(self.non_traces)
            rng.shuffle(well_traces)
            rng.shuffle(non_traces)
            wi = 0
            ni = 0

            for b in range(n_batches):

                # ---------------- batch size ----------------
                if (not self.drop_last) and (b == n_batches - 1):
                    cur_bs = total - (n_batches - 1) * self.bs
                    cur_bs = max(1, int(cur_bs))
                else:
                    cur_bs = self.bs

                # ---------------- well / non-well quota ----------------
                if len(self.well_idx) == 0:
                    kw = 0
                else:
                    kw = min(self.min_well, cur_bs)
                    if len(self.well_idx) < self.min_well:
                        kw = min(kw, len(self.well_idx))
                kn = cur_bs - kw

                chosen = []
                chosen_set = set()

                def _add_idxs(idxs):
                    for ii in idxs:
                        ii = int(ii)
                        if ii not in chosen_set:
                            chosen_set.add(ii)
                            chosen.append(ii)
                            if len(chosen) >= cur_bs * 3:  # 防止极端情况下爆炸
                                break

                # =====================================================
                # (0) ✅ 先注入 2D patch（line × tau）
                # =====================================================
                patch_used = 0
                if self._use_patch and self.grid_index_table is not None and self.samples_full is not None:
                    patch_size_nom = max(1, self.patch_line_block * self.patch_tau_block)
                    n_patch_target = int(round(cur_bs * self.patch_quota))
                    n_patch_target = max(0, min(n_patch_target, cur_bs))
                    n_patches = max(1, n_patch_target // patch_size_nom) if n_patch_target > 0 else 0

                    before0 = len(chosen)
                    for _ in range(n_patches):
                        if len(chosen) >= cur_bs:
                            break

                        # 尝试多次找“命中率高”的 patch
                        ok = False
                        for _try in range(20):
                            gi0 = int(rng.choice(self.indices))
                            l0, t0, tau0 = self.samples_full[int(gi0)]
                            pick = self._take_2d_patch(int(l0), int(t0), int(tau0))
                            if len(pick) >= self.patch_min_keep:
                                _add_idxs(pick)
                                ok = True
                                break
                        if not ok:
                            # 实在找不到也塞一次（可能数据稀疏）
                            gi0 = int(rng.choice(self.indices))
                            l0, t0, tau0 = self.samples_full[int(gi0)]
                            pick = self._take_2d_patch(int(l0), int(t0), int(tau0))
                            _add_idxs(pick)

                    patch_used = len(chosen) - before0

                # =====================================================
                # (0.5) ✅ 再注入 line-block（避免小 batch 强行 16）
                # =====================================================
                line_used = 0
                if self._use_line_block and len(self.line_keys) > 0 and len(chosen) < cur_bs:

                    # 只用非井 quota 塞 line-block，避免后面补井/补非井把它截碎
                    max_line_cap = max(0, int(kn))
                    if max_line_cap >= 3:
                        n_line = int(round(cur_bs * self.line_quota))
                        n_line = min(n_line, max_line_cap)
                        if n_line >= 3:
                            line_block_eff = int(min(self.line_block, n_line, max_line_cap, cur_bs))
                            if line_block_eff >= 3:
                                n_blocks = max(1, n_line // line_block_eff)
                                replace = (len(self.line_keys) < n_blocks)
                                keys = rng.choice(self.line_keys, size=n_blocks, replace=replace)

                                before1 = len(chosen)
                                used_keys = set()
                                for ktt in keys:
                                    ktt = tuple(ktt)
                                    if ktt in used_keys and len(self.line_keys) > 1:
                                        continue
                                    used_keys.add(ktt)

                                    pick = self._take_block_from_line(ktt, line_block_eff, rng)
                                    _add_idxs(pick)

                                    if len(chosen) - before1 >= n_line:
                                        break

                                line_used = len(chosen) - before1

                # 当前 well 数
                wcnt = int(self.wflags_full[np.asarray(chosen, dtype=np.int64)].sum()) if len(chosen) > 0 else 0

                # =====================================================
                # (1) 再补井点（trace-block）
                # =====================================================
                if kw > 0 and len(well_traces) > 0:
                    guard = 0
                    while wcnt < kw and guard < 10000 and len(chosen) < cur_bs:
                        guard += 1
                        if wi >= len(well_traces):
                            rng.shuffle(well_traces)
                            wi = 0
                        key = well_traces[wi]
                        wi += 1

                        need = kw - wcnt
                        kblk = min(self.trace_block, max(1, need))
                        pick = self._take_block_from_trace(key, kblk, rng)

                        before = len(chosen)
                        _add_idxs(pick)
                        if len(chosen) > before:
                            new = chosen[before:]
                            wcnt += int(self.wflags_full[np.asarray(new, dtype=np.int64)].sum())

                # 兜底：井点不足
                if kw > 0 and wcnt < kw and len(self.well_idx) > 0 and len(chosen) < cur_bs:
                    need = kw - wcnt
                    pick = rng.choice(self.well_idx, size=int(need * 3), replace=True).tolist()
                    _add_idxs(pick)
                    wcnt = int(self.wflags_full[np.asarray(chosen, dtype=np.int64)].sum())

                # =====================================================
                # (2) 补非井点（trace-block）
                # =====================================================
                while len(chosen) < cur_bs:
                    need = cur_bs - len(chosen)
                    kblk = min(self.trace_block, max(1, need))

                    if len(non_traces) > 0:
                        if self.non_trace_weights is not None:
                            tid = int(rng.choice(len(non_traces), p=self.non_trace_weights))
                            key = non_traces[tid]
                        else:
                            if ni >= len(non_traces):
                                rng.shuffle(non_traces)
                                ni = 0
                            key = non_traces[ni]
                            ni += 1
                        pick = self._take_block_from_trace(key, kblk, rng)
                        _add_idxs(pick)
                    else:
                        if len(self.non_idx) == 0:
                            break
                        pick = rng.choice(self.non_idx, size=int(need * 2), replace=True).tolist()
                        _add_idxs(pick)

                    if len(chosen_set) >= len(self.indices):
                        break

                # ---------------- truncate & shuffle ----------------
                if len(chosen) > cur_bs:
                    chosen = chosen[:cur_bs]

                batch = np.array(chosen, dtype=np.int64)
                rng.shuffle(batch)

                if self.drop_last and len(batch) < self.bs:
                    continue

                # ---------------- DEBUG ----------------
                do_dbg = (b < self.debug_first) or (self.debug_every > 0 and (b % self.debug_every == 0))
                if do_dbg:
                    n_w = int(self.wflags_full[batch].sum()) if len(batch) > 0 else 0
                    n_n = int(len(batch) - n_w)
                    print(
                        f"[SAMPLER][ep={self._epoch:03d} b={b:04d}] "
                        f"bs={len(batch)} | well_pts={n_w} non_pts={n_n} | "
                        f"patch_used={patch_used} (L×T={self.patch_line_block}×{self.patch_tau_block}, q={self.patch_quota:.2f}) | "
                        f"line_used={line_used} line_block={self.line_block} line_quota={self.line_quota:.2f} | "
                        f"trace_block={self.trace_block}"
                    )

                yield batch.tolist()

            return  # ✅ trace-block 分支结束

        # =========================================================
        # 点级采样分支（原逻辑） + 可选 patch / line-block 注入
        # =========================================================
        well_pool = self.well_idx.copy()
        non_pool  = self.non_idx.copy()
        rng.shuffle(well_pool)
        rng.shuffle(non_pool)

        nW = len(well_pool)
        nN = len(non_pool)

        w_non = None
        if self.nonwell_weight_table is not None and len(self.non_idx) > 0:
            w_non = np.array([self.nonwell_weight_table.get(int(i), 1.0) for i in self.non_idx], dtype=np.float64)
            w_non = w_non / (w_non.sum() + 1e-12)

        wi = 0
        ni = 0

        for b in range(n_batches):
            if (not self.drop_last) and (b == n_batches - 1):
                cur_bs = total - (n_batches - 1) * self.bs
                cur_bs = max(1, int(cur_bs))
            else:
                cur_bs = self.bs

            kw = 0 if nW == 0 else min(self.min_well, cur_bs)
            kn = cur_bs - kw

            chosen = []
            chosen_set = set()

            def _add_idxs(idxs):
                for ii in idxs:
                    ii = int(ii)
                    if ii not in chosen_set:
                        chosen_set.add(ii)
                        chosen.append(ii)
                        if len(chosen) >= cur_bs * 3:
                            break

            # ✅ (0) patch 注入
            patch_used = 0
            if self._use_patch and self.grid_index_table is not None and self.samples_full is not None:
                patch_size_nom = max(1, self.patch_line_block * self.patch_tau_block)
                n_patch_target = int(round(cur_bs * self.patch_quota))
                n_patch_target = max(0, min(n_patch_target, cur_bs))
                n_patches = max(1, n_patch_target // patch_size_nom) if n_patch_target > 0 else 0

                before0 = len(chosen)
                for _ in range(n_patches):
                    if len(chosen) >= cur_bs:
                        break
                    ok = False
                    for _try in range(20):
                        gi0 = int(rng.choice(self.indices))
                        l0, t0, tau0 = self.samples_full[int(gi0)]
                        pick = self._take_2d_patch(int(l0), int(t0), int(tau0))
                        if len(pick) >= self.patch_min_keep:
                            _add_idxs(pick)
                            ok = True
                            break
                    if not ok:
                        gi0 = int(rng.choice(self.indices))
                        l0, t0, tau0 = self.samples_full[int(gi0)]
                        pick = self._take_2d_patch(int(l0), int(t0), int(tau0))
                        _add_idxs(pick)

                patch_used = len(chosen) - before0

            # ✅ (0.5) line-block 注入
            line_used = 0
            if self._use_line_block and len(self.line_keys) > 0 and len(chosen) < cur_bs:
                n_line = int(round(cur_bs * self.line_quota))
                n_line = min(n_line, cur_bs)
                if n_line >= 3:
                    line_block_eff = int(min(self.line_block, n_line, cur_bs))
                    if line_block_eff >= 3:
                        n_blocks = max(1, n_line // line_block_eff)
                        replace = (len(self.line_keys) < n_blocks)
                        keys = rng.choice(self.line_keys, size=n_blocks, replace=replace)

                        before1 = len(chosen)
                        used_keys = set()
                        for ktt in keys:
                            ktt = tuple(ktt)
                            if ktt in used_keys and len(self.line_keys) > 1:
                                continue
                            used_keys.add(ktt)
                            pick = self._take_block_from_line(ktt, line_block_eff, rng)
                            _add_idxs(pick)
                        line_used = len(chosen) - before1

            # 再补 wells
            if kw > 0:
                guard = 0
                while int(self.wflags_full[np.asarray(chosen, dtype=np.int64)].sum()) < kw and guard < 10000 and len(chosen) < cur_bs:
                    guard += 1
                    if wi >= nW:
                        rng.shuffle(well_pool)
                        wi = 0
                    _add_idxs([well_pool[wi]])
                    wi += 1

            # 再补 non
            while len(chosen) < cur_bs:
                need = cur_bs - len(chosen)
                if nN == 0:
                    break
                if w_non is not None:
                    idx_sel = rng.choice(len(self.non_idx), size=int(need * 2), replace=True, p=w_non)
                    _add_idxs(self.non_idx[idx_sel].tolist())
                else:
                    if ni >= nN:
                        rng.shuffle(non_pool)
                        ni = 0
                    _add_idxs(non_pool[ni:ni + need].tolist())
                    ni += need

            if len(chosen) > cur_bs:
                chosen = chosen[:cur_bs]

            batch = np.array(chosen, dtype=np.int64)
            rng.shuffle(batch)

            if self.drop_last and len(batch) < self.bs:
                continue

            do_dbg = (b < self.debug_first) or (self.debug_every > 0 and (b % self.debug_every == 0))
            if do_dbg:
                n_w = int(self.wflags_full[batch].sum()) if len(batch) > 0 else 0
                n_n = int(len(batch) - n_w)
                print(
                    f"[SAMPLER][ep={self._epoch:03d} b={b:04d}] "
                    f"bs={len(batch)} | well_pts={n_w} non_pts={n_n} | "
                    f"patch_used={patch_used} (L×T={self.patch_line_block}×{self.patch_tau_block}, q={self.patch_quota:.2f}) | "
                    f"line_used={line_used} line_block={self.line_block} line_quota={self.line_quota:.2f} | "
                    f"use_trace_block={self._use_trace_block}"
                )

            yield batch.tolist()



def _collate(batch):
    """
    支持两种 Dataset 返回：
      1) (X, y, y_bl, meta)
      2) (X, y, meta)   -> 自动补 y_bl=None
    """
    import torch

    if len(batch) == 0:
        raise RuntimeError("_collate got empty batch")

    # 情况1：四元组
    if len(batch[0]) == 4:
        Xs, ys, y_bls, metas = zip(*batch)
        X = torch.stack(Xs, 0)
        y = torch.stack(ys, 0)
        if any(v is None for v in y_bls):
            y_bl = None
        else:
            y_bl = torch.stack(y_bls, 0)
        return X, y, y_bl, list(metas)



    # 情况2：三元组
    elif len(batch[0]) == 3:
        Xs, ys, metas = zip(*batch)
        X = torch.stack(Xs, 0)
        y = torch.stack(ys, 0)
        y_bl = None
        return X, y, y_bl, list(metas)

    else:
        raise RuntimeError(f"_collate: unexpected sample tuple size={len(batch[0])}")


def _flat_to_cholesky(tril_flat: torch.Tensor, D: int, jitter: float = 1e-6):
    """
    将 (B, D*(D+1)/2) 的下三角扁平参数还原为 L (B, D, D)，
    其中对角线通过 softplus 确保正数，并加上 jitter 稳定。
    """
    B = tril_flat.shape[0]
    L = tril_flat.new_zeros((B, D, D))
    idx = 0
    for i in range(D):
        for j in range(i+1):
            L[:, i, j] = tril_flat[:, idx]
            idx += 1
    # 对角线正定化：softplus + jitter
    diag = torch.nn.functional.softplus(torch.diagonal(L, dim1=1, dim2=2)) + jitter
    for i in range(D):
        L[:, i, i] = diag[:, i]
    return L


def gaussian_nll_fullcov(mu: torch.Tensor, L: torch.Tensor, target: torch.Tensor):
    """
    多元高斯 NLL（均值 mu，协方差 Σ=L L^T）。
    mu / target: (B, D)
    L: (B, D, D) 下三角（对角为正）
    返回标量 loss（batch 平均）
    """
    B, D = mu.shape
    diff = (target - mu).unsqueeze(-1)        # (B,D,1)

    # 解 L z = diff  ->  z = L^{-1} diff
    # 等价 mahal = ||z||^2
    # 使用 triangular_solve 更稳
    z, _ = torch.triangular_solve(diff, L, upper=False)  # (B,D,1)
    mahal = (z.squeeze(-1) ** 2).sum(dim=1)              # (B,)

    # log|Σ| = 2 * sum(log diag(L))
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(dim=1)  # (B,)

    nll = 0.5 * (mahal + logdet + D * math.log(2 * math.pi))                # (B,)
    return nll.mean()

# ===== 放到文件顶部某处（比如 train_epoch 前） =====
def _unpack_forward(out, device):
    """
    更稳健版：
      - 优先用 shape 判断 logvar（是否能 broadcast 到 pred）
      - KL 允许是标量或单元素张量
    """
    import torch

    def _is_scalar_tensor(x):
        return torch.is_tensor(x) and (x.dim() == 0 or x.numel() == 1)

    def _can_broadcast(lv, mu):
        if (lv is None) or (mu is None):
            return False
        if not (torch.is_tensor(lv) and torch.is_tensor(mu)):
            return False
        try:
            _ = mu + lv  # 利用 PyTorch 广播规则试一下
            return True
        except Exception:
            return False

    pred = None
    logvar = None
    kl = torch.tensor(0.0, dtype=torch.float32, device=device)

    if isinstance(out, (tuple, list)):
        L = len(out)

        if L == 4:
            # (mu, logvar, d_rec, kl)
            mu, lv, _, k = out
            pred = mu
            logvar = lv
            kl = k

        elif L == 3:
            a, b, c = out
            pred = a

            # 优先判断 b 是否像 logvar
            if _can_broadcast(b, pred):
                logvar = b
                # c 若像标量，则当 KL；否则忽略（比如 d_rec）
                if _is_scalar_tensor(c):
                    kl = c
            else:
                # b 不像 logvar，那更可能是 KL
                if _is_scalar_tensor(b):
                    kl = b
                # c 若像 logvar，则取 c
                if _can_broadcast(c, pred):
                    logvar = c

        elif L == 2:
            a, b = out
            pred = a

            # b 能 broadcast 到 pred -> 当 logvar；否则当 KL
            if _can_broadcast(b, pred):
                logvar = b
            else:
                if _is_scalar_tensor(b):
                    kl = b
                else:
                    # 兜底：既不是可广播logvar，也不是标量KL，那就当 logvar（或报错都行）
                    logvar = b

        elif L == 1:
            pred = out[0]
        else:
            raise ValueError(f"forward() 返回了长度为 {L} 的 tuple，无法解析")
    else:
        pred = out

    # ---- KL 兜底到 tensor scalar ----
    if kl is None:
        kl = torch.tensor(0.0, dtype=torch.float32, device=device)
    elif not torch.is_tensor(kl):
        kl = torch.as_tensor(kl, dtype=torch.float32, device=device)
    else:
        kl = kl.to(device=device, dtype=torch.float32)

    return pred, logvar, kl



def _resolve_student_df(model=None, default: float = 4.0) -> float:
    """
    统一解析 Student-t 自由度：
      1) model.student_df
      2) ARGS_HOOK.student_df / ARGS_HOOK["student_df"]
      3) fallback default
    """
    # 1) model
    if model is not None and hasattr(model, "student_df"):
        try:
            return float(getattr(model, "student_df"))
        except Exception:
            pass

    # 2) ARGS_HOOK
    hook = globals().get("ARGS_HOOK", None)
    if hook is not None:
        try:
            if isinstance(hook, dict) and ("student_df" in hook):
                return float(hook["student_df"])
            if hasattr(hook, "student_df"):
                return float(getattr(hook, "student_df"))
        except Exception:
            pass

    # 3) default
    return float(default)


def _student_t_nll_diag(pred: torch.Tensor,
                        target: torch.Tensor,
                        logvar: torch.Tensor | None,
                        nu: float = 3.0,
                        model=None) -> torch.Tensor:
    """
    对角 Student-t 负对数似然（逐样本逐通道求和再取均值）

    支持:
      pred/target: (..., D)
      logvar:      (..., D) 或 None

    公式（单维）:
       nll = 0.5*log(nu*pi) + log(s) + 0.5*(nu+1)*log(1 + ((y-mu)^2)/(nu*s^2))
       其中 s = exp(0.5*logvar)
    """
    if pred.shape != target.shape:
        raise ValueError(f"_student_t_nll_diag: pred.shape={pred.shape} != target.shape={target.shape}")

    nu_use = _resolve_student_df(model=model, default=nu)
    nu_t = torch.as_tensor(max(nu_use, 1e-3), device=pred.device, dtype=pred.dtype)

    eps = 1e-8
    diff2 = (target - pred) ** 2

    if logvar is None:
        s2 = torch.ones_like(diff2)
        log_s = torch.zeros_like(diff2)
    else:
        if logvar.shape != pred.shape:
            raise ValueError(f"_student_t_nll_diag: logvar.shape={logvar.shape} != pred.shape={pred.shape}")
        logvar_c = torch.clamp(logvar, min=-10.0, max=6.0)
        s2 = torch.exp(logvar_c).clamp_min(eps)
        log_s = 0.5 * torch.log(s2)

    c0 = 0.5 * torch.log(nu_t * torch.tensor(math.pi, device=pred.device, dtype=pred.dtype))
    t = c0 + log_s + 0.5 * (nu_t + 1.0) * torch.log1p(diff2 / (nu_t * s2 + eps))

    # 对最后一维 D 求和，其他维度取平均
    return t.sum(dim=-1).mean()


def student_t_nll_from_logvar(mu: torch.Tensor,
                              y: torch.Tensor,
                              logvar: torch.Tensor,
                              df: float = 4.0,
                              sigma_floor: float = 0.05,
                              clamp_min: float = -10.0,
                              clamp_max: float = 6.0,
                              eps: float = 1e-6,
                              model=None):
    """
    Heteroscedastic Student-t NLL.

    支持:
      mu,y,logvar: (..., C)

    Returns:
      nll_elem: [same shape as mu]  (per-element negative log-likelihood)
      logvar_c: clamped+floored version used for training
      var:      variance used
    """
    if mu.shape != y.shape or mu.shape != logvar.shape:
        raise ValueError(
            f"student_t_nll_from_logvar: shape mismatch mu={mu.shape}, y={y.shape}, logvar={logvar.shape}"
        )

    logvar_c = torch.clamp(logvar, min=clamp_min, max=clamp_max)
    var = torch.exp(logvar_c).clamp_min(float(sigma_floor) ** 2)
    logvar_c = torch.log(var)

    sq_err = (mu - y) ** 2

    df_use = _resolve_student_df(model=model, default=df)
    nu = torch.as_tensor(max(df_use, 1e-3), device=mu.device, dtype=mu.dtype)

    const = (
        torch.lgamma((nu + 1.0) / 2.0)
        - torch.lgamma(nu / 2.0)
        - 0.5 * torch.log(nu * torch.tensor(math.pi, device=mu.device, dtype=mu.dtype))
    )

    nll_elem = (-const) + 0.5 * logvar_c + 0.5 * (nu + 1.0) * torch.log1p(sq_err / (nu * var + eps))
    return nll_elem, logvar_c, var


def _recon_loss(pred, target, aux=None, loss_type: str = "gauss", model=None):
    """
    通用重构项：

      - loss_type == "gauss":
          * aux is None            -> MSE
          * aux.shape[-1] == D     -> diag-Gaussian NLL
          * aux.shape[-1] == D*(D+1)//2 -> full-cov Gaussian NLL

      - loss_type == "student":
          * aux is None            -> diag Student-t（单位方差）
          * aux.shape[-1] == D     -> diag Student-t
          * aux.shape[-1] == D*(D+1)//2 -> 回退为 Gaussian full-cov

    支持:
      pred/target: (B, D) 或 (B, T, D)
    """
    if pred.shape != target.shape:
        raise ValueError(f"_recon_loss: pred.shape={pred.shape} != target.shape={target.shape}")

    if pred.dim() not in (2, 3):
        raise ValueError(f"_recon_loss: expect pred dim 2 or 3, got {pred.dim()}")

    D = int(pred.shape[-1])

    if loss_type == "gauss":
        if aux is None:
            return F.mse_loss(pred, target)

        if aux.shape[:-1] != pred.shape[:-1]:
            raise ValueError(f"_recon_loss(gauss): aux prefix shape mismatch aux={aux.shape}, pred={pred.shape}")

        if aux.shape[-1] == D:
            logvar = aux
            return torch.mean(torch.exp(-logvar) * (pred - target) ** 2 + logvar)

        elif aux.shape[-1] == D * (D + 1) // 2:
            # 这里假设你工程里已有 _flat_to_cholesky / gaussian_nll_fullcov
            L = _flat_to_cholesky(aux, D)
            return gaussian_nll_fullcov(pred, L, target)

        else:
            raise ValueError(
                f"_recon_loss(gauss): aux last dim={aux.shape[-1]} not matching D or D*(D+1)//2 (D={D})"
            )

    elif loss_type == "student":
        if aux is None:
            return _student_t_nll_diag(
                pred, target, None,
                nu=4.0,
                model=model
            )

        if aux.shape[:-1] != pred.shape[:-1]:
            raise ValueError(f"_recon_loss(student): aux prefix shape mismatch aux={aux.shape}, pred={pred.shape}")

        if aux.shape[-1] == D:
            logvar = aux
            nu_use = _resolve_student_df(model=model, default=4.0)
            return _student_t_nll_diag(pred, target, logvar, nu=nu_use, model=model)

        elif aux.shape[-1] == D * (D + 1) // 2:
            # Full Student-t 推导复杂，这里仍回退到 Gaussian full-cov
            L = _flat_to_cholesky(aux, D)
            return gaussian_nll_fullcov(pred, L, target)

        else:
            raise ValueError(f"_recon_loss(student): aux dim mismatch (got {aux.shape[-1]})")

    else:
        raise ValueError(f"Unknown loss_type={loss_type}")


def _spectral_loss_from_flat(x_flat, y_flat, n_angles, win, device):
    """
    x_flat,y_flat: (B, A*W) 的窗口输入
    对还原后的 (B, A, W) 沿 W 维做 rFFT 幅值对齐
    """
    if x_flat.shape != y_flat.shape:
        raise ValueError(f"_spectral_loss_from_flat: x_flat.shape={x_flat.shape} != y_flat.shape={y_flat.shape}")

    if x_flat.dim() != 2:
        raise ValueError(f"_spectral_loss_from_flat: expect 2D flat input, got {x_flat.dim()}D")

    B = int(x_flat.shape[0])
    need_dim = int(n_angles) * int(win)
    if int(x_flat.shape[1]) != need_dim:
        raise ValueError(
            f"_spectral_loss_from_flat: last dim={x_flat.shape[1]} != n_angles*win={need_dim}"
        )

    X = x_flat.reshape(B, int(n_angles), int(win))
    Y = y_flat.reshape(B, int(n_angles), int(win))

    XF = torch.fft.rfft(X, dim=-1)
    YF = torch.fft.rfft(Y, dim=-1)
    magX = torch.abs(XF)
    magY = torch.abs(YF)

    K = int(magX.shape[-1])
    w = torch.linspace(0.2, 1.0, K, device=device, dtype=magX.dtype)
    loss = ((magX - magY) ** 2 * w).mean()
    return loss


def _apply_temp_to_logvar(logvar: torch.Tensor | None, temp_scale) -> torch.Tensor | None:
    """
    把温度缩放应用到 logvar（σ -> τ·σ 等价于 logvar += 2logτ）
    支持形状:
      (B, C), (B, T, C), ... 只要最后一维是通道维
    """
    if (logvar is None) or (temp_scale is None):
        return logvar

    tau = F.softplus(temp_scale.tau_raw) + 1e-6   # (C,)
    view_shape = [1] * (logvar.dim() - 1) + [-1]
    return logvar + 2.0 * torch.log(tau.view(*view_shape))


def _lowfreq_seq(seq: torch.Tensor, fs_hz: float, fcut: float):
    """
    低通滤波（0 ~ fcut Hz），用于低频先验
    seq: (M, T, C)
    """
    if seq is None:
        return None

    if seq.dim() != 3:
        raise ValueError(f"_lowfreq_seq expects (M,T,C), got {tuple(seq.shape)}")

    M, T, C = seq.shape
    if T < 2:
        return seq

    S = torch.fft.rfft(seq, dim=1)  # (M, K, C)
    freq = torch.fft.rfftfreq(T, d=1.0 / float(fs_hz)).to(seq.device)

    mask = (freq <= float(fcut))  # (K,)
    while mask.dim() < S.dim():
        mask = mask.unsqueeze(0)

    S_lf = S * mask
    seq_lf = torch.fft.irfft(S_lf, n=T, dim=1)
    return seq_lf

class EMALossBalancer:
    """
    EMA-based loss balancing:
      scaled_i = raw_i * (target / (ema_i + eps))
    with optional clamp to avoid extreme scaling.

    Use: total, scales = balancer(raw_terms, step)
    """
    def __init__(self, names, decay=0.99, eps=1e-8, target=1.0,
                 clamp_min=0.05, clamp_max=20.0, warmup_steps=50, device="cpu"):
        self.names = list(names)
        self.decay = float(decay)
        self.eps = float(eps)
        self.target = float(target)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)
        self.warmup_steps = int(warmup_steps)

        self.ema = {n: torch.tensor(0.0, device=device) for n in self.names}
        self.inited = {n: False for n in self.names}

    @torch.no_grad()
    def update_ema(self, raw_terms: dict):
        for n in self.names:
            if n not in raw_terms:
                continue
            v = raw_terms[n]
            if not torch.is_tensor(v):
                v = torch.tensor(float(v), device=self.ema[n].device)
            v = v.detach()
            if not torch.isfinite(v):
                continue
            if (not self.inited[n]) or (self.ema[n].item() == 0.0):
                self.ema[n].copy_(v)
                self.inited[n] = True
            else:
                self.ema[n].mul_(self.decay).add_(v * (1.0 - self.decay))

    def __call__(self, raw_terms: dict, step: int):
        """
        raw_terms: dict(name -> scalar tensor), 已包含语义权重(lambda_xxx)后的项
        step: global step
        returns:
          total_scaled_loss, scales(dict)
        """
        device = self.ema[self.names[0]].device

        # =========================
        # 1) 构造“用于更新 EMA 的安全项”
        #    - 只用 finite
        #    - 只用 > tiny 的项（避免 0 把 EMA 拉成 0 -> scale 飙到 clamp_max）
        #    - 对极端离群做截断（winsorize）
        # =========================
        safe_terms = {}
        tiny = 1e-8

        for n, v in raw_terms.items():
            if not torch.is_tensor(v):
                v = torch.tensor(float(v), device=device)
            else:
                v = v.to(device)

            # 不更新非有限
            if not torch.isfinite(v).all():
                continue

            # 用绝对值判断是否“有效”
            v_abs = v.detach().abs()

            # 太小就不更新 EMA（但仍可参与 total loss）
            if v_abs.item() < tiny:
                continue

            # spike 抑制：如果已经有 EMA 基线，限制 v_abs 不要远超 EMA（避免尖峰把 EMA 拉爆）
            # 允许最大 50 倍（可调：20~100）
            if (n in self.ema) and self.inited.get(n, False):
                base = (self.ema[n].detach().abs() + self.eps)
                cap = 50.0 * base
                v_use = torch.clamp(v_abs, max=cap) * v.detach().sign()
            else:
                v_use = v

            safe_terms[n] = v_use

        if len(safe_terms) > 0 and step >= 0:  # 或 step >= self.warmup_steps//2
            self.update_ema(safe_terms)
        # =========================
        # 2) 计算 scales + total
        #    注意：scale 用 EMA；但 loss 总是用 raw_terms（不丢项）
        # =========================
        scales = {}
        total = None

        for n, v in raw_terms.items():
            if not torch.is_tensor(v):
                v = torch.tensor(float(v), device=device)
            else:
                v = v.to(device)

            if (n in self.ema) and self.inited.get(n, False) and (step >= self.warmup_steps):
                # 若 EMA 非常小（接近 0），直接用 1，避免 scale 直接撞 clamp_max
                denom = (self.ema[n] + self.eps)
                if denom.item() < 1e-6:
                    s = torch.tensor(1.0, device=device)
                else:
                    s = self.target / denom
                    s = torch.clamp(s, self.clamp_min, self.clamp_max)
            else:
                s = torch.tensor(1.0, device=device)

            scales[n] = s
            term = v * s
            total = term if total is None else (total + term)

        if total is None:
            total = torch.tensor(0.0, device=device)

        return total, scales


class PhysEMANormalizer:
    """
    用 EMA 估计 misfit/prior 的典型尺度，并将其归一化到 O(1)
    """
    def __init__(self, decay=0.99, eps=1e-8, clamp_scale=(1e-3, 1e3), device="cpu"):
        self.decay = float(decay)
        self.eps = float(eps)
        self.clamp_min, self.clamp_max = clamp_scale
        self.device = torch.device(device)

        self._ema_misfit = None
        self._ema_prior  = None
        self.inited = False

    @torch.no_grad()
    def update(self, misfit: torch.Tensor, prior: torch.Tensor):
        m = misfit.detach().float().abs().mean().to(self.device)
        p = prior.detach().float().abs().mean().to(self.device)

        if not self.inited:
            self._ema_misfit = m.clone()
            self._ema_prior  = p.clone()
            self.inited = True
        else:
            self._ema_misfit.mul_(self.decay).add_(m * (1 - self.decay))
            self._ema_prior.mul_(self.decay).add_(p * (1 - self.decay))

        # clamp 防止极端 batch 让尺度崩掉
        self._ema_misfit.clamp_(self.clamp_min, self.clamp_max)
        self._ema_prior.clamp_(self.clamp_min, self.clamp_max)

    def normalize(self, misfit: torch.Tensor, prior: torch.Tensor):
        if not self.inited:
            return misfit, prior, None, None

        # ✅ scale 作为常数，不需要梯度
        s_m = self._ema_misfit.detach().to(device=misfit.device, dtype=misfit.dtype)
        s_p = self._ema_prior.detach().to(device=prior.device, dtype=prior.dtype)

        return misfit / (s_m + self.eps), prior / (s_p + self.eps), s_m, s_p

import torch
import torch.nn.functional as F

def lateral_second_order_loss_line(
    pred: torch.Tensor,
    metas,
    beta: float = 0.5,
    use_smoothl1: bool = True,
    chan_weight: torch.Tensor | None = None,   # shape (1,C)
    max_gap: int = 8,                          # 允许的 line 索引间隔
):
    """
    二阶横向连续性：对固定 (t, tau) 的 line 方向 l 做二阶差分约束
      d2 = p(l_{i-1}) - 2*p(l_i) + p(l_{i+1})

    pred : (B,C)
    metas: list of (l,t,tau,is_well)
    返回:
      loss: 标量 tensor (可导)
      triples: 使用到的三元组数量（用于日志）
    """
    device = pred.device
    B, C = pred.shape

    if B < 3:
        return pred.new_tensor(0.0), 0

    # (t, tau) -> [(l, idx), ...]
    groups = {}
    for i, m in enumerate(metas):
        if not (isinstance(m, (list, tuple)) and len(m) >= 3):
            continue
        l, t, tau = int(m[0]), int(m[1]), int(m[2])
        groups.setdefault((t, tau), []).append((l, i))

    d2_list = []
    triples = 0

    for (t, tau), lst in groups.items():
        if len(lst) < 3:
            continue
        lst.sort(key=lambda x: x[0])  # sort by l

        # 用相邻三点构三元组 (i-1, i, i+1)
        for k in range(1, len(lst) - 1):
            l0, i0 = lst[k - 1]
            l1, i1 = lst[k]
            l2, i2 = lst[k + 1]

            # gap 约束：左右相邻都不能太远
            if (l1 - l0) > max_gap or (l2 - l1) > max_gap:
                continue

            p0 = pred[i0]
            p1 = pred[i1]
            p2 = pred[i2]
            d2 = p0 - 2.0 * p1 + p2  # (C,)
            d2_list.append(d2)
            triples += 1

    if triples == 0:
        return pred.new_tensor(0.0), 0

    d2_all = torch.stack(d2_list, dim=0)  # (T,C)

    # 通道权重
    if chan_weight is not None:
        d2_all = d2_all * chan_weight  # broadcast to (T,C)

    if use_smoothl1:
        # 让 d2 -> 0
        loss = F.smooth_l1_loss(d2_all, torch.zeros_like(d2_all), reduction="sum", beta=beta)
    else:
        loss = (d2_all ** 2).sum()

    # ✅ 关键：按 triples 和通道数归一，稳定量级（也更利于调 lambda）
    loss = loss / (triples + 1e-6)
    loss = loss / (C + 1e-6)

    return loss, triples

import torch
import torch.nn.functional as F

def lateral_tv_loss_line_torch(
    pred: torch.Tensor,
    metas,
    max_gap: int = 3,
    beta: float = 0.5,
    chan_weight: torch.Tensor | None = None,
):
    """
    纯 torch 横向连续性（line 方向）：
    - 在 batch 内，根据 metas 把点按 (t, tau) 分组
    - 每组内按 l 排序，连接相邻点（gap<=max_gap）形成 pair
    - loss = SmoothL1( pred[j]-pred[i] , 0 )  -> 鼓励横向平滑/连续
    返回：lat_raw(torch.Tensor, requires_grad=True), lat_pairs(int)
    """
    device = pred.device
    B, C = pred.shape
    if chan_weight is None:
        chan_weight = pred.new_ones(1, C)  # (1,C)
    else:
        chan_weight = chan_weight.to(device=device, dtype=pred.dtype).view(1, C)

    # -------- 1) 用 python 建 pair（索引选择不可导没关系，只要 pred 的算子可导）--------
    groups = {}  # key=(t,tau) -> list[(l, idx)]
    for i, m in enumerate(metas):
        if not (isinstance(m, (list, tuple)) and len(m) >= 3):
            continue
        l, t, tau = int(m[0]), int(m[1]), int(m[2])
        groups.setdefault((t, tau), []).append((l, i))

    pairs_i = []
    pairs_j = []
    for (_, _), lst in groups.items():
        if len(lst) < 2:
            continue
        lst.sort(key=lambda x: x[0])  # sort by l
        for k in range(len(lst) - 1):
            l1, i1 = lst[k]
            l2, i2 = lst[k + 1]
            if abs(l2 - l1) <= max_gap:
                pairs_i.append(i1)
                pairs_j.append(i2)

    lat_pairs = len(pairs_i)
    if lat_pairs == 0:
        return pred.new_tensor(0.0), 0

    idx_i = torch.as_tensor(pairs_i, device=device, dtype=torch.long)
    idx_j = torch.as_tensor(pairs_j, device=device, dtype=torch.long)

    # -------- 2) 关键：loss 必须直接从 pred 的张量运算得到（保证梯度）--------
    dp = pred.index_select(0, idx_j) - pred.index_select(0, idx_i)  # (P,C)
    dp = dp * chan_weight  # channel weight

    # SmoothL1 to 0
    lat_raw = F.smooth_l1_loss(dp, torch.zeros_like(dp), reduction="mean", beta=beta)
    lat_raw = torch.nan_to_num(lat_raw, nan=0.0, posinf=0.0, neginf=0.0)
    return lat_raw, lat_pairs

class PositiveShift:
    """
    把任意标量 loss 平移到正数：x_pos = x_raw + shift
    shift 基于历史最小值，保证 x_pos >= floor
    """
    def __init__(self, floor: float = 1e-3, freeze_after: int = 2000):
        self.floor = float(floor)
        self.freeze_after = int(freeze_after)
        self.min_seen = float("inf")
        self.shift = 0.0
        self.n = 0

    def update(self, x: float):
        self.n += 1
        if self.n <= self.freeze_after:
            if x < self.min_seen:
                self.min_seen = x
            self.shift = max(0.0, -self.min_seen + self.floor)

    def apply(self, x_tensor):
        if self.shift == 0.0:
            return x_tensor
        return x_tensor + x_tensor.new_tensor(self.shift)

class LossShiftEMA:
    """
    只用于把可能为负的 loss（尤其 NLL）平移到正数区间，供显示/ratio/EMA-balancer 使用。
    不影响训练梯度：内部全部 detach + clamp。
    """
    def __init__(self, decay=0.99, eps=1e-6, device="cpu"):
        self.decay = float(decay)
        self.eps = float(eps)
        self.device = torch.device(device)
        self.inited = False
        self.ema_neg_attr = None
        self.ema_neg_well = None  # 可选：well_term 也可能负

    @torch.no_grad()
    def _ema_update(self, ema, x):
        # ema <- decay*ema + (1-decay)*x
        if ema is None:
            return x.clone()
        ema.mul_(self.decay).add_(x * (1.0 - self.decay))
        return ema

    @torch.no_grad()
    def update(self, attr_loss=None, well_term=None, enabled=True):
        if not enabled:
            return
        if not self.inited:
            self.inited = True

        if attr_loss is not None:
            a = attr_loss.detach().float().to(self.device)
            neg = F.relu(-a)  # 只跟踪“负的幅度”
            self.ema_neg_attr = self._ema_update(self.ema_neg_attr, neg)

        if well_term is not None:
            w = well_term.detach().float().to(self.device)
            neg = F.relu(-w)
            self.ema_neg_well = self._ema_update(self.ema_neg_well, neg)

    @torch.no_grad()
    def shift_attr(self, attr_loss: torch.Tensor):
        if (not self.inited) or (self.ema_neg_attr is None):
            # 没初始化就至少 clamp 到正数，避免画图炸
            return torch.clamp(attr_loss.detach(), min=self.eps)
        s = self.ema_neg_attr.to(device=attr_loss.device, dtype=attr_loss.dtype)
        return torch.clamp(attr_loss.detach() + s + self.eps, min=self.eps)

    @torch.no_grad()
    def shift_well(self, well_term: torch.Tensor):
        if (not self.inited) or (self.ema_neg_well is None):
            return torch.clamp(well_term.detach(), min=0.0)
        s = self.ema_neg_well.to(device=well_term.device, dtype=well_term.dtype)
        return torch.clamp(well_term.detach() + s, min=0.0)



@torch.no_grad()
def predict_section_t_fused(
    model,
    ds,                 # VolumeWindowDataset 实例（已经有 ds.X_mean/X_std, ds.Y_mean/Y_std）
    device,
    t_idx: int,         # 固定 trace index
    l_ids=None,         # 要预测哪些 line（默认全 L）
    tau_min=None,       # tau 范围（默认 [h, N-h-1]）
    tau_max=None,
    batch_size: int = 256,
    fuse_radius_tau: int = 2,        # 时间融合半径（2 -> 5点核）
    fuse_sigma_tau: float = 1.0,     # 高斯 sigma
    fuse_kind: str = "gaussian",     # "gaussian" / "box" / "median"
    fuse_radius_line: int = 0,       # 可选：沿 line 再融合（建议 0~1）
    fuse_sigma_line: float = 1.0,
):
    """
    输出：
      pred_raw  : [L_sel, T_len, 3]  未融合（逐 tau 独立预测）
      pred_fuse : [L_sel, T_len, 3]  融合后（更连续）
      tau_ids   : [T_len]            对应的 tau index
      l_ids     : [L_sel]            对应的 line index
    """
    model.eval()
    L, T, A, N = ds.stack.shape
    h = ds.win // 2

    if l_ids is None:
        l_ids = np.arange(L, dtype=np.int32)
    else:
        l_ids = np.asarray(l_ids, dtype=np.int32)

    if tau_min is None:
        tau_min = h
    if tau_max is None:
        tau_max = N - h - 1
    tau_ids = np.arange(tau_min, tau_max + 1, dtype=np.int32)

    # --------- 先逐点预测（stride=1）---------
    # 结果存 [L_sel, T_len, 3]
    pred_raw = np.zeros((len(l_ids), len(tau_ids), 3), dtype=np.float32)

    # 预取归一化参数
    X_mean = ds.X_mean.astype(np.float32)  # [A]
    X_std  = ds.X_std.astype(np.float32)   # [A]
    X_std  = np.maximum(X_std, 1e-6)

    # 批处理组织：把所有 (li, tau) flatten 成一个列表
    pairs = [(i_li, int(li), int(t_idx), int(tau))
             for i_li, li in enumerate(l_ids)
             for tau in tau_ids]

    def _batch_to_tensor(batch_pairs):
        # 返回 X: [B, A, line_ctx, win]
        Xs = []
        for (_, li, ti, tau) in batch_pairs:
            X = ds._get_x_patch_25d(li, ti, tau)  # [A, line_ctx, win] float32
            Xn = (X - X_mean[:, None, None]) / X_std[:, None, None]
            Xs.append(Xn)
        Xb = np.stack(Xs, axis=0)  # [B,A,line_ctx,win]
        return torch.from_numpy(Xb).float()

    for s in range(0, len(pairs), batch_size):
        batch_pairs = pairs[s:s+batch_size]
        Xb = _batch_to_tensor(batch_pairs).to(device, non_blocking=(device.type=="cuda"))

        out = model(Xb, return_kl=False) if "return_kl" in model.forward.__code__.co_varnames else model(Xb)
        # out 可能是 (mu, logvar, kl) 或 mu
        if isinstance(out, (tuple, list)):
            mu = out[0]
        else:
            mu = out

        mu = mu.detach()
        # 反归一化到物理域
        mu_phys = ds.denormalize_y(mu).detach().cpu().numpy()  # [B,3]

        # 写回 pred_raw
        for k, (i_li, li, ti, tau) in enumerate(batch_pairs):
            j_tau = int(tau - tau_min)
            pred_raw[i_li, j_tau, :] = mu_phys[k]

    # --------- 融合（沿 tau）---------
    pred_fuse = pred_raw.copy()

    if fuse_radius_tau > 0:
        K = 2 * fuse_radius_tau + 1

        if fuse_kind == "gaussian":
            xs = np.arange(-fuse_radius_tau, fuse_radius_tau + 1, dtype=np.float32)
            w = np.exp(-0.5 * (xs / max(fuse_sigma_tau, 1e-6))**2)
            w = w / (w.sum() + 1e-12)  # [K]
        elif fuse_kind == "box":
            w = np.ones((K,), dtype=np.float32) / float(K)
        elif fuse_kind == "median":
            w = None
        else:
            raise ValueError(f"Unknown fuse_kind={fuse_kind}")

        # 用 torch 做 1D conv（更快 & pad 更方便）
        x = torch.from_numpy(pred_raw).permute(0, 2, 1).contiguous()  # [L_sel, 3, T_len]
        x = x.float()

        if fuse_kind == "median":
            # 中值滤波（简单实现：滑窗堆叠再取 median）
            pad = fuse_radius_tau
            x_pad = F.pad(x, (pad, pad), mode="reflect")  # [L,3,T+2pad]
            chunks = [x_pad[:, :, i:i+len(tau_ids)] for i in range(0, 2*pad+1)]
            x_stack = torch.stack(chunks, dim=0)  # [K,L,3,T]
            x_med = x_stack.median(dim=0).values  # [L,3,T]
            y = x_med
        else:
            w_t = torch.from_numpy(w).view(1, 1, K).float()
            w_t = w_t.to(x.device)
            pad = fuse_radius_tau
            x_pad = F.pad(x, (pad, pad), mode="reflect")
            y = F.conv1d(x_pad, w_t.expand(3, 1, K), groups=3)

        pred_fuse = y.permute(0, 2, 1).cpu().numpy()  # [L_sel,T,3]

    # --------- 可选：沿 line 再轻微融合（一般 0~1 就够）---------
    if fuse_radius_line > 0:
        K = 2 * fuse_radius_line + 1
        xs = np.arange(-fuse_radius_line, fuse_radius_line + 1, dtype=np.float32)
        w = np.exp(-0.5 * (xs / max(fuse_sigma_line, 1e-6))**2)
        w = w / (w.sum() + 1e-12)

        x = torch.from_numpy(pred_fuse).permute(2, 1, 0).contiguous()  # [3,T,L]
        x = x.float()
        w_t = torch.from_numpy(w).view(1, 1, K).float()
        pad = fuse_radius_line
        x_pad = F.pad(x, (pad, pad), mode="reflect")
        y = F.conv1d(x_pad, w_t.expand(3, 1, K), groups=3)  # [3,T,L]
        pred_fuse = y.permute(2, 1, 0).cpu().numpy()  # [L,T,3]

    return pred_raw, pred_fuse, tau_ids, l_ids

def build_scale_tril_3x3(chol_params: torch.Tensor,
                         diag_eps: float = 1e-4,
                         diag_max: float = 3.0,
                         offdiag_scale: float = 0.35) -> torch.Tensor:
    """
    chol_params: (B, win, 6)
    返回:
      L: (B, win, 3, 3), lower-triangular, diagonal > 0

    参数顺序约定:
      [a, b, c, d, e, f] ->
      [[l11,   0,   0],
       [l21, l22,   0],
       [l31, l32, l33]]

    稳定化策略：
      - 对角: softplus + clamp
      - 非对角: tanh 压缩，再按 sqrt(diag_i * diag_j) 缩放
    """
    import torch
    import torch.nn.functional as F

    assert chol_params.shape[-1] == 6, f"chol_params last dim must be 6, got {chol_params.shape}"

    a, b, c, d, e, f = torch.unbind(chol_params, dim=-1)

    # -----------------------------
    # diagonal > 0
    # -----------------------------
    l11 = F.softplus(a) + diag_eps
    l22 = F.softplus(c) + diag_eps
    l33 = F.softplus(f) + diag_eps

    # clamp diagonal to avoid extreme variance
    l11 = torch.clamp(l11, min=diag_eps, max=diag_max)
    l22 = torch.clamp(l22, min=diag_eps, max=diag_max)
    l33 = torch.clamp(l33, min=diag_eps, max=diag_max)

    # -----------------------------
    # off-diagonal stabilization
    #   raw -> tanh -> scaled by geometric mean of diagonals
    # -----------------------------
    s12 = torch.sqrt(torch.clamp(l11 * l22, min=diag_eps))
    s13 = torch.sqrt(torch.clamp(l11 * l33, min=diag_eps))
    s23 = torch.sqrt(torch.clamp(l22 * l33, min=diag_eps))

    l21 = torch.tanh(b) * offdiag_scale * s12
    l31 = torch.tanh(d) * offdiag_scale * s13
    l32 = torch.tanh(e) * offdiag_scale * s23

    # Reviewer 1-1 ablation: retain identical network/head and suppress only
    # cross-parameter scale terms. The full model remains the default.
    if str(globals().get("COVARIANCE_MODE", "full")).lower() == "diagonal":
        l21 = torch.zeros_like(l21)
        l31 = torch.zeros_like(l31)
        l32 = torch.zeros_like(l32)

    # -----------------------------
    # assemble
    # -----------------------------
    B, W = a.shape
    L = torch.zeros(B, W, 3, 3, device=chol_params.device, dtype=chol_params.dtype)

    L[..., 0, 0] = l11
    L[..., 1, 0] = l21
    L[..., 1, 1] = l22
    L[..., 2, 0] = l31
    L[..., 2, 1] = l32
    L[..., 2, 2] = l33

    return L

def scale_tril_to_scale_matrix(L: torch.Tensor) -> torch.Tensor:
    """Return Student-t scale matrix S = L @ L.T (not the covariance)."""
    return L @ L.transpose(-1, -2)


def scale_tril_to_cov(L: torch.Tensor, nu) -> torch.Tensor:
    """Return the true covariance of a multivariate Student-t (requires nu > 2)."""
    nu_t = torch.as_tensor(nu, device=L.device, dtype=L.dtype)
    if bool(torch.any(nu_t <= 2.0)):
        raise ValueError("Student-t covariance exists only for degrees of freedom nu > 2.")
    return scale_tril_to_scale_matrix(L) * (nu_t / (nu_t - 2.0))

def multivariate_student_t_nll(y: torch.Tensor,
                               mu: torch.Tensor,
                               scale_tril: torch.Tensor,
                               nu,
                               reduction: str = "mean") -> torch.Tensor:
    assert y.shape == mu.shape
    assert y.shape[-1] == 3
    D = y.shape[-1]

    if not torch.is_tensor(nu):
        nu = torch.tensor(float(nu), device=y.device, dtype=y.dtype)
    else:
        nu = nu.to(device=y.device, dtype=y.dtype)

    nu = torch.clamp(nu, min=1e-3)

    diff = (y - mu).unsqueeze(-1)  # (B, win, 3, 1)

    maha_vec = torch.cholesky_solve(diff, scale_tril)  # (B, win, 3, 1)
    delta = (diff.transpose(-1, -2) @ maha_vec).squeeze(-1).squeeze(-1)  # (B, win)
    delta = torch.clamp(delta, min=0.0)

    diag_L = torch.diagonal(scale_tril, dim1=-2, dim2=-1)  # (B, win, 3)
    logdet = 2.0 * torch.sum(torch.log(diag_L + 1e-12), dim=-1)  # (B, win)

    # Correct negative log-normalizing constant for multivariate Student-t.
    c = (
            torch.lgamma(nu / 2.0)
            - torch.lgamma((nu + D) / 2.0)
            + 0.5 * logdet
            + (D / 2.0) * torch.log(nu * torch.tensor(math.pi, device=y.device, dtype=y.dtype))
    )

    t = ((nu + D) / 2.0) * torch.log1p(delta / nu)

    nll = c + t

    if reduction == "none":
        return nll
    elif reduction == "sum":
        return nll.sum()
    else:
        return nll.mean()

def sample_multivariate_student_t(mu: torch.Tensor,
                                  scale_tril: torch.Tensor,
                                  nu,
                                  n_samples: int,
                                  max_scale: float | None = None,
                                  max_mahalanobis_scale: float | None = None) -> torch.Tensor:
    """
    稳健版 multivariate Student-t 采样

    参数:
      mu:         (..., 3)
      scale_tril: (..., 3, 3)
      nu:         scalar df
      n_samples:  采样数
      max_scale:  对 sqrt(nu/u) 的上限裁剪，抑制极端重尾
      max_mahalanobis_scale:
                  对最终 whitened sample 幅度再做一次软裁剪

    返回:
      samples: (n_samples, ..., 3)
    """
    import torch

    device = mu.device
    dtype = mu.dtype

    if not torch.is_tensor(nu):
        nu = torch.tensor(float(nu), device=device, dtype=dtype)
    else:
        nu = nu.to(device=device, dtype=dtype)

    nu = torch.clamp(nu, min=1e-3)

    base_shape = mu.shape[:-1]
    D = mu.shape[-1]
    assert D == 3, f"Expected last dim=3, got {D}"

    # -----------------------------
    # Gaussian base
    # -----------------------------
    z = torch.randn((n_samples,) + base_shape + (D, 1), device=device, dtype=dtype)

    # correlated Gaussian part
    Lz = torch.matmul(scale_tril.unsqueeze(0), z).squeeze(-1)   # (n_samples, ..., 3)

    # -----------------------------
    # Student-t radial scaling
    #   u ~ Chi2(nu) = Gamma(nu/2, rate=1/2)
    # -----------------------------
    gamma = torch.distributions.Gamma(concentration=nu / 2.0, rate=0.5)
    u = gamma.sample((n_samples,) + base_shape).to(device=device, dtype=dtype)

    scale = torch.sqrt(nu / (u + 1e-12)).unsqueeze(-1)   # (n_samples, ..., 1)

    # ✅ 稳健：裁掉极端尾部
    if max_scale is not None and max_scale > 0:
        scale = torch.clamp(scale, max=float(max_scale))

    # first pass
    delta = Lz * scale

    # ✅ 再做一次软裁剪：限制最终扰动过大
    if max_mahalanobis_scale is not None and max_mahalanobis_scale > 0:
        delta = max_mahalanobis_scale * torch.tanh(delta / max_mahalanobis_scale)

    samples = mu.unsqueeze(0) + delta
    return samples


@torch.no_grad()
def evaluate_student_t_calibration(model, loader, ds, device, out_dir,
                                   nu=6.0, n_weight_samples=16, n_t_samples=128, save_pdf=True):
    """Evaluate PW3 marginal coverage, interval width, joint NLL and ensemble CRPS.

    Uses the preserved gated-mean head and its single joint Student-t distribution.
    Student-t sampling is untruncated so the reported intervals retain the model's
    actual heavy-tail semantics. Only well-flagged rows in the supplied loader count.
    """
    import csv
    import numpy as np

    was_training = model.training
    model.eval()
    y_all, samples_all, nll_draws = [], [], []
    try:
        for batch in loader:
            if len(batch) == 4:
                X, y, y_bl, metas = batch
            else:
                X, y, metas = batch
            mask = torch.as_tensor(
                [bool(m[3]) if isinstance(m, (list, tuple)) and len(m) >= 4 else False for m in metas],
                dtype=torch.bool, device=device
            )
            if not bool(mask.any()):
                continue
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            tc = int(y.shape[1] // 2)
            y_c = y[mask, tc, :]
            batch_samples = []
            batch_nll = []
            for _ in range(int(n_weight_samples)):
                out = model(X, return_kl=False)
                mu, chol = out[0], out[1]
                mu_c = mu[mask, tc, :]
                L = build_scale_tril_3x3(chol[mask, tc, :].unsqueeze(1)).squeeze(1)
                nll = multivariate_student_t_nll(
                    y_c.unsqueeze(1), mu_c.unsqueeze(1), L.unsqueeze(1),
                    nu=nu, reduction="none"
                ).squeeze(1)
                batch_nll.append(-nll)
                draws = sample_multivariate_student_t(
                    mu_c, L, nu=nu, n_samples=int(n_t_samples),
                    max_scale=None, max_mahalanobis_scale=None
                )
                batch_samples.append(draws)
            # [n_weight*n_t, n_well_samples, 3]
            batch_samples = torch.cat(batch_samples, dim=0)
            y_all.append(y_c.detach().cpu().numpy())
            samples_all.append(batch_samples.detach().cpu().numpy())
            # Posterior predictive log likelihood: log mean of conditional densities.
            logp = torch.stack(batch_nll, dim=0)
            nll_draws.append((-torch.logsumexp(logp, dim=0) + math.log(float(logp.shape[0]))).detach().cpu().numpy())
    finally:
        model.train(was_training)

    if not y_all:
        print("[CALIBRATION][WARN] no well-labelled samples in the supplied loader; skip.", flush=True)
        return None

    y_n = np.concatenate(y_all, axis=0)
    ens_n = np.concatenate(samples_all, axis=1)  # [S_total,N_total,3]; concatenate batches along held-out sample axis
    nll_n = np.concatenate(nll_draws, axis=0)
    y_mean = np.asarray(ds.Y_mean, dtype=np.float64).reshape(3,)
    y_std = np.asarray(ds.Y_std, dtype=np.float64).reshape(3,)
    y = y_n * y_std[None, :] + y_mean[None, :]
    ens = ens_n * y_std[None, None, :] + y_mean[None, None, :]

    # Marginal central intervals from the posterior predictive ensemble.
    rows = []
    for ci, pname in enumerate(("Vp", "Vs", "RHOB")):
        for level in (0.50, 0.80, 0.90, 0.95):
            alpha = (1.0 - level) / 2.0
            lo = np.quantile(ens[:, :, ci], alpha, axis=0)
            hi = np.quantile(ens[:, :, ci], 1.0 - alpha, axis=0)
            picp = float(np.mean((y[:, ci] >= lo) & (y[:, ci] <= hi)))
            mpiw = float(np.mean(hi - lo))
            rows.append({"parameter": pname, "nominal_coverage": level,
                         "empirical_coverage": picp, "mean_interval_width": mpiw})

    # Exact CRPS of the empirical predictive ensemble, O(S log S).
    sorted_ens = np.sort(ens, axis=0)
    count = ens.shape[0]
    coefficients = (2*np.arange(1,count+1)-count-1).reshape(-1,1,1)
    crps = np.mean(np.abs(ens-y[None,:,:]),axis=0) - np.sum(
        coefficients*sorted_ens,axis=0)/(count*count)
    nll_mean_normalized = float(np.mean(nll_n))
    # Change-of-variables correction: y_phys = y_norm * std + mean, hence
    # NLL_phys = NLL_norm + sum(log(std_j)) for the 3-D joint density.
    log_jacobian = float(np.log(np.maximum(y_std, 1e-12)).sum())
    nll_mean_physical = nll_mean_normalized + log_jacobian

    for ci, pname in enumerate(("Vp", "Vs", "RHOB")):
        rows.append({"parameter": pname, "nominal_coverage": "CRPS",
                     "empirical_coverage": float(np.mean(crps[:, ci])),
                     "mean_interval_width": ""})
    rows.append({"parameter": "Joint", "nominal_coverage": "NLL_normalized",
                 "empirical_coverage": nll_mean_normalized, "mean_interval_width": ""})
    rows.append({"parameter": "Joint", "nominal_coverage": "NLL_physical_units",
                 "empirical_coverage": nll_mean_physical, "mean_interval_width": ""})

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "PW3_student_t_calibration.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["parameter", "nominal_coverage", "empirical_coverage", "mean_interval_width"])
        writer.writeheader(); writer.writerows(rows)

    # Reliability diagram: nominal central-interval coverage versus empirical coverage.
    import matplotlib.pyplot as plt
    nominal = np.asarray((0.50, 0.80, 0.90, 0.95), dtype=np.float64)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", linewidth=1.2, label="Ideal calibration")
    for ci, pname in enumerate(("Vp", "Vs", "RHOB")):
        empirical = np.asarray([
            rows[ci * 4 + j]["empirical_coverage"] for j in range(4)
        ], dtype=np.float64)
        ax.plot(nominal, empirical, marker="o", linewidth=1.8, label=pname)
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal coverage probability")
    ax.set_ylabel("Empirical coverage probability")
    ax.set_title("PW3 Student-t predictive calibration")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    reliability_png = os.path.join(out_dir, "PW3_reliability_diagram.png")
    reliability_pdf = os.path.join(out_dir, "PW3_reliability_diagram.pdf")
    fig.savefig(reliability_png, dpi=300, bbox_inches="tight")
    if save_pdf: fig.savefig(reliability_pdf, bbox_inches="tight")
    plt.close(fig)

    json_path = os.path.join(out_dir, "PW3_student_t_calibration.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "joint_nll_normalized": nll_mean_normalized,
            "joint_nll_physical_units": nll_mean_physical,
            "nll_log_jacobian_correction": log_jacobian,
            "mc_weight_samples": int(n_weight_samples),
            "student_t_samples_per_weight": int(n_t_samples),
            "total_posterior_predictive_samples_per_location": int(n_weight_samples) * int(n_t_samples),
            "crps": {p: float(np.mean(crps[:, i])) for i, p in enumerate(("Vp", "Vs", "RHOB"))},
            "coverage": rows[:12],
            "reliability_diagram": reliability_png,
            "note": "Intervals/CRPS use untruncated posterior-predictive Student-t samples; evaluated on PW3 only. NLL is reported in both standardized and physical units."
        }, f, ensure_ascii=False, indent=2)
    print(
        f"[CALIBRATION] saved: {csv_path}; reliability={reliability_png}; "
        f"joint_NLL_norm={nll_mean_normalized:.6g}; joint_NLL_physical={nll_mean_physical:.6g}; "
        f"MC={int(n_weight_samples)}x{int(n_t_samples)}",
        flush=True
    )
    return {
        "joint_nll_normalized": nll_mean_normalized,
        "joint_nll_physical_units": nll_mean_physical,
        "crps": {p: float(np.mean(crps[:, i])) for i, p in enumerate(("Vp", "Vs", "RHOB"))}
    }



@torch.no_grad()
@torch.no_grad()
def evaluate_fixed_model_noise_robustness(model, loader, ds, device, out_dir,
                                          snr_levels=(None, 20, 15, 10),
                                          n_weight_samples=4, seed=2026):
    """
    Evaluate one already-trained model on noisy versions of the held-out pseudo-well.
    The network is NOT retrained at any SNR. Noise is added to raw seismic patches
    before train-only normalization; when line-difference channels are enabled they
    are recomputed from the noisy raw angle gathers.
    SNR is defined per angle as 20*log10(signal_RMS/noise_RMS).
    """
    import csv
    import numpy as np

    was_training = model.training
    model.eval()
    rows = []
    A = len(ds.angles_idx)
    hl = int(ds.line_ctx) // 2
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    try:
        for snr_db in snr_levels:
            y_chunks, p_chunks = [], []
            # Make the noise realization reproducible for each SNR.
            # Common weight samples and common noise direction isolate SNR effects.
            torch.manual_seed(int(seed))
            if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))
            rng = np.random.default_rng(int(seed))
            for batch in loader:
                if len(batch) == 4:
                    _, y, _, metas = batch
                else:
                    _, y, metas = batch
                y = y.to(device, non_blocking=(torch.device(device).type == "cuda"))
                well_mask = torch.as_tensor(
                    [bool(m[3]) if isinstance(m, (list, tuple)) and len(m) >= 4 else False
                     for m in metas],
                    dtype=torch.bool, device=device
                )
                if not bool(well_mask.any()):
                    continue

                noisy_patches = []
                for meta in metas:
                    l, t, tau = int(meta[0]), int(meta[1]), int(meta[2])
                    raw_patch = np.asarray(ds._get_x_patch_25d(l, t, tau), dtype=np.float32)
                    raw_base = raw_patch[:A].copy()
                    sig_rms = np.sqrt(np.mean(raw_base ** 2, axis=(1, 2)) + 1e-12)
                    noise_rms = np.zeros_like(sig_rms) if snr_db is None else sig_rms / (10.0 ** (float(snr_db) / 20.0))
                    noise = rng.normal(
                        loc=0.0, scale=noise_rms[:, None, None], size=raw_base.shape
                    ).astype(np.float32)
                    noisy_base = raw_base + noise

                    if bool(getattr(ds, "add_line_diff", False)):
                        center = noisy_base[:, hl, :]
                        noisy_patch = np.concatenate(
                            [noisy_base, noisy_base - center[:, None, :]], axis=0
                        )
                    else:
                        noisy_patch = noisy_base

                    extra_start = 2 * A if bool(getattr(ds, "add_line_diff", False)) else A
                    if raw_patch.shape[0] > extra_start:
                        # Preserve deterministic time position / other non-seismic features.
                        noisy_patch = np.concatenate([noisy_patch, raw_patch[extra_start:]], axis=0)

                    if ds.X_mean.ndim == 2:
                        xn = (noisy_patch - ds.X_mean[:, None, :]) / ds.X_std[:, None, :]
                    else:
                        xn = (noisy_patch - ds.X_mean[:, None, None]) / ds.X_std[:, None, None]
                    noisy_patches.append(xn.astype(np.float32))

                X_noisy = torch.from_numpy(np.stack(noisy_patches, axis=0)).to(
                    device=device, dtype=torch.float32
                )
                y_center = y[:, y.shape[1] // 2, :][well_mask]
                pred_draws = []
                for _ in range(max(1, int(n_weight_samples))):
                    out = model(X_noisy, return_kl=False)
                    pred_draws.append(out[0][:, out[0].shape[1] // 2, :])
                pred_center = torch.stack(pred_draws, dim=0).mean(dim=0)[well_mask]

                y_phys = ds.denormalize_y(y_center).detach().cpu().numpy()
                p_phys = ds.denormalize_y(pred_center).detach().cpu().numpy()
                y_chunks.append(y_phys)
                p_chunks.append(p_phys)

            if not y_chunks:
                print(f"[NOISE-ROBUSTNESS][WARN] no held-out well labels for SNR={snr_db} dB.")
                continue

            y_true = np.concatenate(y_chunks, axis=0)
            y_pred = np.concatenate(p_chunks, axis=0)
            for j, pname in enumerate(("Vp", "Vs", "RHOB")):
                err = y_pred[:, j] - y_true[:, j]
                rmse = float(np.sqrt(np.mean(err ** 2)))
                mae = float(np.mean(np.abs(err)))
                ss_res = float(np.sum(err ** 2))
                ss_tot = float(np.sum((y_true[:, j] - np.mean(y_true[:, j])) ** 2))
                r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
                rows.append({
                    "snr_db": "clean" if snr_db is None else float(snr_db), "parameter": pname, "n": int(len(y_true)),
                    "rmse": rmse, "mae": mae, "r2": r2
                })

    finally:
        model.train(was_training)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None: torch.cuda.set_rng_state_all(cuda_rng)

    if not rows:
        return None

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "PW3_fixed_model_noise_robustness.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["snr_db", "parameter", "n", "rmse", "mae", "r2"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[NOISE-ROBUSTNESS] saved fixed-model SNR test: {csv_path}", flush=True)
    return rows


def train_epoch_vaim(
    model, loader, optimizer_main, optimizer_phys, beta_kl, device,
    physics_loss_fn=None, phys_norm=None, lambda_well: float = 0.0, denormalize_fn=None,
    kl_scheduler=None, epoch_idx: int = 1, temp_scale=None,
    lambda_lat=0.05, warm_lat_ep=8, lat_max_gap: int = 8,
    dt: float = 0.001,
    fdom_vaim: float = 45.0,
    lambda_vaim: float = 0.10,
    lf_cut: float = 8.0,
    lowfreq_weight: float = 0.05,
    lambda_recon: float = 0.02,
    loss_balancer=None,
    global_step_start: int = 0,
    warmup_phys: int = 10,
    phys_debug_epochs=(10, 11, 12),
    ema_decay: float = 0.99,
    ema_target: float = 1.0,
    ema_warmup_steps: int = 100,
    ema_clamp_min: float = 0.05,
    ema_clamp_max: float = 20.0,
    grad_debug_every: int = 0,
    grad_debug_topk: int = 12,
    print_ema_every: int = 200,
    print_phys_debug_every: int = 200,
    y_mean_t=None,
    y_std_t=None,
    rhob_std_thresh: float = 1e-6,
    rhob_check_every: int = 200,
    auto_w_phys: bool = True,
    phys_auto_every: int = 200,
    phys_auto_start_ep: int = 3,
    phys_target_ratio: float = 10.0,
    phys_ema: float = 0.2,
    phys_w_min: float = 1e-3,
    phys_w_max: float = 2.0,
    shift_pack: dict = None,
    well_channel_weights=(1.0, 1.0, 3.0),
):
    """
    Sequence + multivariate Student-t version
    ----------------------------------------
    约定：
      pred / y / y_bl : (B, win, 3)
      d_rec           : (B, win, A)
      chol_params     : (B, win, 6)
    """
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    # ---------------------------
    # dt_eff / fs_eff
    # ---------------------------
    ds_local = getattr(loader, "dataset", None)
    time_stride = int(getattr(ds_local, "time_stride", 1)) if ds_local is not None else 1
    if time_stride < 1:
        time_stride = 1
    dt_eff = float(dt) * float(time_stride)
    fs_eff = 1.0 / dt_eff

    # ---------------------------
    # ✅ Scheme A shifters
    # ---------------------------
    if shift_pack is None:
        shift_pack = getattr(train_epoch_vaim, "_shift_pack", None)
        if shift_pack is None:
            shift_pack = {
                "total": PositiveShift(floor=1e-3, freeze_after=2000),
                "attr":  PositiveShift(floor=1e-3, freeze_after=2000),
                "well":  PositiveShift(floor=1e-3, freeze_after=2000),
            }
            setattr(train_epoch_vaim, "_shift_pack", shift_pack)

    shift_total = shift_pack["total"]
    shift_attr  = shift_pack["attr"]
    shift_well  = shift_pack["well"]

    # ---------------------------
    # torch denorm
    # ---------------------------
    _warned_denorm = False
    _Y_mean = None
    _Y_std = None
    if (y_mean_t is not None) and (y_std_t is not None):
        _Y_mean = torch.as_tensor(y_mean_t, device=device, dtype=torch.float32).view(1, 1, -1)
        _Y_std  = torch.as_tensor(y_std_t,  device=device, dtype=torch.float32).view(1, 1, -1)

    def denorm_t(z: torch.Tensor) -> torch.Tensor:
        nonlocal _warned_denorm
        if denormalize_fn is not None:
            out = denormalize_fn(z)
            if torch.is_tensor(out):
                return out
            if not _warned_denorm:
                print("[DENORM][WARN] denormalize_fn returned non-torch; fallback to y_mean/y_std or identity.", flush=True)
                _warned_denorm = True
        if (_Y_mean is not None) and (_Y_std is not None):
            if z.dim() == 2:
                Ym = _Y_mean.view(1, -1).to(z.dtype)
                Ys = _Y_std.view(1, -1).to(z.dtype)
                return z * Ys + Ym
            return z * _Y_std.to(z.dtype) + _Y_mean.to(z.dtype)
        if not _warned_denorm:
            print("[DENORM][WARN] No denormalize_fn and no y_mean/y_std -> identity.", flush=True)
            _warned_denorm = True
        return z

    # ---------------------------
    # extract center line seismic
    # returns:
    #   X_centerline_seq : (B, win, A)
    #   X_center         : (B, A)
    # ---------------------------
    def _extract_centerline_and_center(X: torch.Tensor, A_hint: int = None):
        def _slice_channels(x: torch.Tensor) -> torch.Tensor:
            if A_hint is None:
                return x
            A = int(A_hint)
            if A <= 0:
                return x
            if x.dim() >= 2 and x.size(1) > A:
                return x[:, :A, ...].contiguous()
            return x

        if X.dim() == 2:
            if A_hint is None or int(A_hint) <= 0:
                raise ValueError("X is 2D [B,A*win] but A_hint is not provided.")
            A_hint = int(A_hint)
            in_dim = int(X.shape[1])
            if in_dim % A_hint != 0:
                raise ValueError(f"X.shape[1]={in_dim} not divisible by A_hint={A_hint}")
            win = in_dim // A_hint
            X_centerline = X.reshape(int(X.shape[0]), A_hint, win).contiguous()  # (B,A,win)
            X_centerline = _slice_channels(X_centerline)
            X_center = X_centerline[:, :, win // 2].contiguous()                 # (B,A)
            X_centerline_seq = X_centerline.transpose(1, 2).contiguous()         # (B,win,A)
            return X_centerline_seq, X_center

        if X.dim() == 3:
            # X: [B, C, win]
            X_centerline = _slice_channels(X.contiguous())                       # (B,A,win)
            X_center = X_centerline[:, :, X_centerline.shape[-1] // 2].contiguous()
            X_centerline_seq = X_centerline.transpose(1, 2).contiguous()         # (B,win,A)
            return X_centerline_seq, X_center

        if X.dim() == 4:
            # X: [B, C, line_ctx, win] -> take center line -> [B, C, win]
            lc = int(X.shape[2])
            X_centerline = X[:, :, lc // 2, :].contiguous()                      # (B,C,win)
            X_centerline = _slice_channels(X_centerline)
            X_center = X_centerline[:, :, X_centerline.shape[-1] // 2].contiguous()
            X_centerline_seq = X_centerline.transpose(1, 2).contiguous()         # (B,win,A)
            return X_centerline_seq, X_center

        raise ValueError(f"Unexpected X.dim={X.dim()} shape={tuple(X.shape)}")

    # ---------------------------
    # physics warmup freeze
    # ---------------------------
    phys_model = getattr(physics_loss_fn, "physics_model", None) if physics_loss_fn is not None else None
    if phys_model is not None:
        freeze = (int(epoch_idx) < int(warmup_phys))
        for p in phys_model.parameters():
            p.requires_grad_(not freeze)
        if int(epoch_idx) == int(warmup_phys) - 1:
            print(f"[PHYS] warmup active (<{warmup_phys}) -> physics_model frozen this epoch.", flush=True)
        if int(epoch_idx) == int(warmup_phys):
            print(f"[PHYS] warmup done (>= {warmup_phys}) -> physics_model unfrozen from this epoch.", flush=True)

    # ------------------ train begin ------------------
    model.train()
    progress_bar = tqdm(loader, desc="Training")
    iters_per_epoch = len(loader)

    total_samples = 0

    # RAW totals
    total_loss = 0.0
    total_attr = 0.0
    total_recon_raw = 0.0
    total_recon_term = 0.0
    total_kl = 0.0
    total_kl_w = 0.0
    total_phys = 0.0
    total_lat = 0.0
    total_lat_pairs = 0
    total_mse_for_log = 0.0
    total_well_loss = 0.0
    total_well_term = 0.0
    total_gate_reg = 0.0   # ✅ NEW

    # FOR_LOG totals
    total_loss_for_log = 0.0
    total_attr_for_log = 0.0
    total_well_term_for_log = 0.0

    rhob_bad = False
    _warned_rhob_bad = False
    _warned_no_drec = False

    # sequence weights: (1,1,3)
    chan_weight = torch.tensor([1.0, 1.0, 12.0], device=device).view(1, 1, -1)

    for it, (X, y, y_bl, metas) in enumerate(progress_bar):
        step = int(global_step_start) + int(it)
        nonblock = (device.type == "cuda")

        X = X.to(device, non_blocking=nonblock)
        y = y.to(device, non_blocking=nonblock)                 # (B,win,3)
        y_bl = y_bl.to(device, non_blocking=nonblock) if y_bl is not None else None

        if y_bl is not None:
            y_bl = torch.nan_to_num(y_bl, nan=0.0, posinf=0.0, neginf=0.0)
            y_bl = torch.clamp(y_bl, min=-8.0, max=8.0)

        B = int(X.shape[0])

        optimizer_main.zero_grad(set_to_none=True)
        if optimizer_phys is not None:
            optimizer_phys.zero_grad(set_to_none=True)

        # -------- forward --------
        try:
            out = model(X, return_kl=True)
        except TypeError:
            out = model(X)

        if not isinstance(out, (tuple, list)):
            raise RuntimeError(f"[TRAIN] Expected tuple/list model output, got type={type(out)}")

        extra = None
        if len(out) >= 5:
            mu_attr, chol_params, d_rec, kl, extra = out[:5]
        elif len(out) >= 4:
            mu_attr, chol_params, d_rec, kl = out[:4]
        else:
            raise RuntimeError(
                "[TRAIN] Expected model output like "
                "(mu_attr, chol_params, d_rec, kl[, extra]), "
                f"but got len={len(out)}"
            )

        pred = mu_attr.contiguous()                              # (B,win,3)
        y = y.contiguous()

        if chol_params is None:
            raise RuntimeError("[TRAIN] chol_params is None. multivariate Student-t requires chol_params.")
        chol_params = chol_params.contiguous()
        L_attr = build_scale_tril_3x3(chol_params)              # (B,win,3,3)

        if d_rec is not None and torch.is_tensor(d_rec):
            d_rec = d_rec.contiguous()

        if pred.dim() != 3 or pred.size(-1) < 3:
            raise RuntimeError(f"[TRAIN] pred must be (B,win,3), got shape={tuple(pred.shape)}")
        if y.dim() != 3 or y.size(-1) < 3:
            raise RuntimeError(f"[TRAIN] y must be (B,win,3), got shape={tuple(y.shape)}")

        C = int(pred.shape[-1])

        # ---- RHOB 退化诊断：只检查训练井标签，不读取非井真实 Mod ----
        well_mask_list = [bool(m[3]) if (isinstance(m, (list, tuple)) and len(m) >= 4) else False
                          for m in metas]
        mask = torch.as_tensor(well_mask_list, dtype=torch.bool, device=pred.device)
        if (not rhob_bad) and bool(mask.any()) and ((it < 3) or ((it % int(rhob_check_every) == 0) and (it > 0))):
            try:
                y_phys = denorm_t(y[mask])  # training wells only
                if torch.is_tensor(y_phys) and (y_phys.dim() == 3) and (y_phys.size(-1) >= 3):
                    rh_std = float(y_phys[..., 2].detach().float().std().cpu().item())
                    if rh_std < float(rhob_std_thresh):
                        rhob_bad = True
                        if not _warned_rhob_bad:
                            print(
                                f"[TRAIN][RHOB][AUTO] degenerate RHOB: std={rh_std:.3e} < {float(rhob_std_thresh):.3e}. "
                                f"Mask RHOB in attr/vaim/well/lat/physics.",
                                flush=True
                            )
                            _warned_rhob_bad = True
            except Exception:
                pass

        chan_mask = pred.new_ones((1, 1, C))
        if (C >= 3) and rhob_bad:
            chan_mask[..., 2] = 0.0

        pred_m = pred * chan_mask
        y_m    = y * chan_mask
        y_bl_m = (y_bl * chan_mask) if (y_bl is not None and torch.is_tensor(y_bl) and y_bl.shape == y.shape) else y_bl

        # weights
        w = chan_weight
        if w.shape[-1] != C:
            w = torch.ones((1, 1, C), device=device, dtype=pred.dtype)
        w = w * chan_mask
        den_w = (w.sum() + 1e-12)

        # ---------------------------
        # recon
        # d_rec: (B,win,A)
        # X_centerline_seq: (B,win,A)
        # ---------------------------
        loss_recon = pred.new_tensor(0.0)
        recon_term = pred.new_tensor(0.0)
        if d_rec is not None and torch.is_tensor(d_rec):
            A = int(d_rec.shape[-1])
            X_centerline_seq, _ = _extract_centerline_and_center(X, A_hint=A)

            if torch.is_tensor(X_centerline_seq) and X_centerline_seq.dim() == 3 and X_centerline_seq.size(-1) != A:
                X_centerline_seq = X_centerline_seq[..., :A]

            # R3-2: ignore wavelet-padding artifacts, same valid-support region
            # as the full Aki-Richards/Ricker physics misfit below.
            k_recon = int(getattr(phys_model, "wavelet_len", 1))
            pad_recon = k_recon // 2
            if (k_recon > 1) and d_rec.shape[1] > 2 * pad_recon:
                sl = slice(pad_recon, d_rec.shape[1] - pad_recon)
                rec_valid = d_rec[:, sl, :]
                obs_valid = X_centerline_seq[:, sl, :]
            else:
                rec_valid, obs_valid = d_rec, X_centerline_seq
            loss_recon = _recon_loss(rec_valid, obs_valid, aux=None, loss_type="student")
            recon_term = float(lambda_recon) * loss_recon
        else:
            if not _warned_no_drec:
                print("[RECON][WARN] d_rec is None. recon_term=0.", flush=True)
                _warned_no_drec = True

        # Explicit sparse-well supervision mask. Nonwell Mod labels are never used
        # by the Student-t likelihood or the point-error objective.
        # ---------------------------
        # mse_for_log and supervised Student-t NLL: training wells only
        # ---------------------------
        if bool(mask.any()):
            err_w = pred_m[mask] - y_m[mask]
            mse_for_log = (((err_w ** 2) * w).sum(dim=(1, 2)) /
                           (float(pred.shape[1]) * den_w)).mean()
            df_use = float(getattr(model, "student_df", 6.0))
            attr_loss = multivariate_student_t_nll(
                y=y_m[mask], mu=pred_m[mask], scale_tril=L_attr[mask],
                nu=df_use, reduction="mean"
            )
        else:
            mse_for_log = pred.new_tensor(0.0)
            attr_loss = pred.new_tensor(0.0)

        # ---------------------------
        # ✅ gate entropy regularization
        #   防止门控权重过早塌缩到单个候选均值（不是概率混合密度）
        # ---------------------------
        gate_reg = pred.new_tensor(0.0)
        if isinstance(extra, dict) and ("gate" in extra):
            gate = extra["gate"]   # [B,win,K]
            if torch.is_tensor(gate):
                gate_safe = gate.clamp_min(1e-8)
                gate_entropy = -(gate_safe * torch.log(gate_safe)).sum(dim=-1).mean()
                gate_reg = -1e-3 * gate_entropy   # 轻微鼓励混合
                gate_reg = torch.nan_to_num(gate_reg, nan=0.0, posinf=0.0, neginf=0.0)


        # ---------------------------
        # KL
        # ---------------------------
        kl_term = kl.mean() if torch.is_tensor(kl) and kl.dim() > 0 else kl
        if not torch.is_tensor(kl_term):
            kl_term = pred.new_tensor(float(kl_term))

        beta_now = float(beta_kl)
        if kl_scheduler is not None:
            beta_now = float(kl_scheduler(epoch_idx, it, iters_per_epoch, beta_max=float(beta_kl)))
        kl_term_w = float(beta_now) * kl_term

        # ==========================================================
        # well term（sequence版）
        # ==========================================================
        well_cnt = int(mask.sum().item())

        loss_well = pred.new_tensor(0.0)
        well_term = pred.new_tensor(0.0)

        if float(lambda_well) > 0.0 and well_cnt > 0:
            pm = pred_m[mask].contiguous()         # (Bw,win,3)
            ym = y_m[mask].contiguous()

            base_well_w = torch.tensor(well_channel_weights, device=pm.device, dtype=pm.dtype).view(1, 1, -1)
            if base_well_w.shape[-1] != C:
                base_well_w = pm.new_ones((1, 1, C))
            well_w = base_well_w * chan_mask
            den_well = (well_w.sum() + 1e-12)

            base_well = ((((pm - ym) ** 2) * well_w).sum(dim=(1, 2)) / (float(pm.shape[1]) * den_well)).mean()

            shape_terms = []
            groups = {}
            for i in range(B):
                if well_mask_list[i]:
                    l_, t_, tau_, _ = metas[i]
                    groups.setdefault((int(l_), int(t_)), []).append((int(tau_), i))

            for (_, _), lst in groups.items():
                if len(lst) < 2:
                    continue
                lst.sort(key=lambda z: z[0])
                idxs = [j for (_, j) in lst]
                p_seq = pred_m[idxs]
                y_seq = y_m[idxs]

                dp = p_seq[1:] - p_seq[:-1]
                dy = y_seq[1:] - y_seq[:-1]
                shape_terms.append(F.smooth_l1_loss(dp, dy, reduction='mean', beta=0.5))

            well_shape = torch.stack(shape_terms).mean() if len(shape_terms) > 0 else pred.new_tensor(0.0)

            loss_well = base_well + 0.3 * well_shape
            well_term = float(lambda_well) * loss_well

        # ---------------------------
        # physics（sequence版，继续吃 pred_m/y_m）
        # ---------------------------
        loss_physics = pred.new_tensor(0.0)
        if physics_loss_fn is not None:
            physics_loss_dict = physics_loss_fn(
                pred=pred_m,
                target=y_m,
                kl_divergence=kl_term,
                seismic_input=X,
                denormalize_fn=denorm_t,
                lowfreq_target=y_bl_m,
                well_mask=mask
            )

            misfit = physics_loss_dict.get("physics_misfit", None)
            prior = physics_loss_dict.get("prior_loss", None)
            rp_raw = physics_loss_dict.get("rock_prior", None)
            gain_reg = physics_loss_dict.get("gain_regularization", pred.new_tensor(0.0))
            if not torch.is_tensor(gain_reg):
                gain_reg = pred.new_tensor(float(gain_reg))
            ploss = physics_loss_dict.get("physics_loss", None)

            raw_ok = (
                    torch.is_tensor(misfit) and torch.is_tensor(prior) and
                    getattr(misfit, "requires_grad", False) and getattr(prior, "requires_grad", False)
            )

            if not raw_ok:
                loss_physics = ploss if torch.is_tensor(ploss) else pred.new_tensor(0.0)
            else:
                if phys_norm is not None:
                    phys_norm.update(misfit, prior)
                    misfit_n, prior_n, _, _ = phys_norm.normalize(misfit, prior)
                else:
                    misfit_n, prior_n = misfit, prior

                w_prior_rel = float(getattr(physics_loss_fn, "prior_weight", 0.0))
                w_rp_rel = float(getattr(physics_loss_fn, "rp_weight", 0.0))
                w_phys = float(getattr(physics_loss_fn, "physics_weight", 0.0))

                rp_n = pred.new_tensor(0.0)
                if rp_raw is not None:
                    rp_n = torch.clamp(rp_raw, 0.0, 10.0)

                w_avo_rel = float(getattr(physics_loss_fn, "avo_weight", 1.0))
                physics_core_term = (w_avo_rel * misfit_n + w_prior_rel * prior_n
                                     + w_rp_rel * rp_n + 1e-3 * gain_reg)

                if bool(auto_w_phys) \
                        and (epoch_idx >= int(phys_auto_start_ep)) \
                        and (epoch_idx >= int(warmup_phys)) \
                        and (step % int(phys_auto_every) == 0) and (step > 0):
                    try:
                        phys_model = getattr(physics_loss_fn, "physics_model", None) if (
                                    physics_loss_fn is not None) else None
                        if phys_model is not None:
                            any_trainable = any(getattr(p, "requires_grad", False) for p in phys_model.parameters())
                            if not any_trainable:
                                print(f"[PHYS-AUTO][SKIP] step={step} physics_model frozen -> skip auto weight.",
                                      flush=True)
                                raise RuntimeError("skip_auto_due_to_frozen_phys_model")

                        g_main = torch.autograd.grad(attr_loss, pred, retain_graph=True, allow_unused=True)[0]
                        g_core = torch.autograd.grad(physics_core_term, pred, retain_graph=True, allow_unused=True)[0]

                        g_main_m = 0.0 if g_main is None else float(g_main.detach().abs().mean().cpu().item())
                        g_core_m = 0.0 if g_core is None else float(g_core.detach().abs().mean().cpu().item())

                        g_core_eps = 5e-5
                        g_main_eps = 5e-5
                        if (g_core_m < g_core_eps) or (g_main_m < g_main_eps):
                            print(
                                f"[PHYS-AUTO][SKIP] step={step} g_main={g_main_m:.3e} g_core={g_core_m:.3e} (<eps) -> skip.",
                                flush=True)
                        else:
                            w_star = g_main_m / (float(phys_target_ratio) * g_core_m + 1e-12)
                            w_star = float(max(float(phys_w_min), min(float(phys_w_max), w_star)))

                            w_new = (1.0 - float(phys_ema)) * float(w_phys) + float(phys_ema) * float(w_star)

                            up_ratio = 1.20
                            down_ratio = 0.83
                            w_new = float(min(float(w_new), float(w_phys) * up_ratio))
                            w_new = float(max(float(w_new), float(w_phys) * down_ratio))

                            w_new = float(max(float(phys_w_min), min(float(phys_w_max), w_new)))

                            try:
                                setattr(physics_loss_fn, "physics_weight", w_new)
                            except Exception:
                                pass

                            print(
                                f"[PHYS-AUTO] step={step} g_main={g_main_m:.3e} g_core={g_core_m:.3e} "
                                f"w_star={w_star:.3e} w_phys: {float(w_phys):.3e} -> {w_new:.3e}",
                                flush=True
                            )
                            w_phys = w_new
                    except Exception as e:
                        if "skip_auto_due_to_frozen_phys_model" not in repr(e):
                            print("[PHYS-AUTO][WARN] failed:", repr(e), flush=True)

                loss_physics = float(w_phys) * physics_core_term

            loss_physics = torch.nan_to_num(loss_physics, nan=0.0, posinf=0.0, neginf=0.0)

        # ---------------------------
        # LAT（sequence版）
        # ---------------------------
        lat_raw = pred.new_tensor(0.0)
        lat_term = pred.new_tensor(0.0)
        lat_pairs = 0

        if (float(lambda_lat) > 0.0) and (int(epoch_idx) >= int(warm_lat_ep)):
            edge_w_line = pred.new_ones((B, 1, 1))
            try:
                if X.dim() == 4:
                    win = int(X.shape[-1])
                    xc = X[..., win // 2]
                    gl = xc[:, :, 1:] - xc[:, :, :-1]
                    gl_mag = gl.abs().mean(dim=1, keepdim=True).mean(dim=-1, keepdim=True)
                    edge_alpha = 8.0
                    edge_w_line = torch.exp(-edge_alpha * gl_mag).clamp(0.15, 1.0)
            except Exception:
                edge_w_line = pred.new_ones((B, 1, 1))

            groups = {}
            for i, m in enumerate(metas):
                if not (isinstance(m, (list, tuple)) and len(m) >= 3):
                    continue
                l_, t_, tau_ = int(m[0]), int(m[1]), int(m[2])
                groups.setdefault((t_, tau_), []).append((l_, i))

            lat_terms = []
            max_gap = int(lat_max_gap) if lat_max_gap is not None else 8
            if max_gap < 1:
                max_gap = 1

            for _, lst in groups.items():
                if len(lst) < 3:
                    continue
                lst.sort(key=lambda x: x[0])

                seg = [lst[0]]
                for (l_i, idx_i) in lst[1:]:
                    l_prev = seg[-1][0]
                    if abs(int(l_i) - int(l_prev)) <= max_gap:
                        seg.append((l_i, idx_i))
                    else:
                        if len(seg) >= 3:
                            idxs = [ii for (_, ii) in seg]
                            p = pred_m[idxs]
                            d2 = p[2:] - 2.0 * p[1:-1] + p[:-2]
                            w_edge = edge_w_line[idxs][1:-1]
                            eps = 1e-3
                            lat_terms.append((w_edge * torch.sqrt(d2 * d2 + eps)).mean())
                            lat_pairs += int(d2.shape[0])
                        seg = [(l_i, idx_i)]

                if len(seg) >= 3:
                    idxs = [ii for (_, ii) in seg]
                    p = pred_m[idxs]
                    d2 = p[2:] - 2.0 * p[1:-1] + p[:-2]
                    w_edge = edge_w_line[idxs][1:-1]
                    eps = 1e-3
                    lat_terms.append((w_edge * torch.sqrt(d2 * d2 + eps)).mean())
                    lat_pairs += int(d2.shape[0])

            if len(lat_terms) > 0:
                lat_raw = torch.stack(lat_terms).mean()
                lat_term = float(lambda_lat) * lat_raw
                lat_term = torch.nan_to_num(lat_term, nan=0.0, posinf=0.0, neginf=0.0)

        # ==========================================================
        # total loss (RAW for backward)
        # ==========================================================
        loss_raw = attr_loss + gate_reg + recon_term + kl_term_w + loss_physics + lat_term + well_term
        loss_raw = torch.nan_to_num(loss_raw, nan=0.0, posinf=0.0, neginf=0.0)

        # ==========================================================
        # Scheme A: shift-to-positive ONLY for logging/balancing
        # ==========================================================
        shift_total.update(float(loss_raw.detach().cpu().item()))
        shift_attr.update(float(attr_loss.detach().cpu().item()))
        shift_well.update(float(well_term.detach().cpu().item()))

        loss_for_log = shift_total.apply(loss_raw)
        attr_for_log = shift_attr.apply(attr_loss)
        well_for_log = shift_well.apply(well_term)

        # backward uses RAW
        loss_raw.backward()

        # clip grads
        if (optimizer_phys is not None) and (physics_loss_fn is not None) and hasattr(physics_loss_fn, "physics_model"):
            torch.nn.utils.clip_grad_norm_(physics_loss_fn.physics_model.parameters(), max_norm=1.0)

        for p in model.parameters():
            if p.grad is not None:
                p.grad.data = torch.nan_to_num(p.grad.data, nan=0.0, posinf=1e6, neginf=-1e6)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer_main.step()
        if optimizer_phys is not None:
            optimizer_phys.step()

        # stats（按样本数加权）
        total_samples += B
        total_loss += float(loss_raw.item()) * B
        total_attr += float(attr_loss.item()) * B
        total_recon_raw += float(loss_recon.item()) * B
        total_recon_term += float(recon_term.item()) * B
        total_kl += float(kl_term.item()) * B
        total_kl_w += float(kl_term_w.item()) * B
        total_phys += float(loss_physics.item()) * B
        total_lat += float(lat_term.item()) * B
        total_mse_for_log += float(mse_for_log.item()) * B
        total_lat_pairs += int(lat_pairs)

        total_well_loss += float(loss_well.item()) * B
        total_well_term += float(well_term.item()) * B

        # ✅ NEW: gate regularization stats
        total_gate_reg += float(gate_reg.item()) * B

        total_loss_for_log += float(loss_for_log.item()) * B
        total_attr_for_log += float(attr_for_log.item()) * B
        total_well_term_for_log += float(well_for_log.item()) * B

        den = max(1, total_samples)

        progress_bar.set_postfix({
            "loss": f"{(total_loss_for_log / den):.4f}",
            "attr": f"{(total_attr_for_log / den):.4f}",
            "gate": f"{(total_gate_reg / den):.4f}",  # ✅ NEW
            "recon": f"{(total_recon_term / den):.4f}",
            "β·kl": f"{(total_kl_w / den):.4f}",
            "phys": f"{(total_phys / den):.4f}",
            "lat": f"{(total_lat / den):.4f}",
            "well": f"{(total_well_term_for_log / den):.4f}",
            "rhob_bad": int(rhob_bad),
        })

    tau_now = None
    # multivariate Student-t 版不再用 temp_scale/logvar
    # 这里保留返回字段兼容旧日志
    try:
        tau_now = None
    except Exception:
        pass

    denom = max(1, int(total_samples))
    ret = {
        "loss": total_loss / denom,
        "attr_loss": total_attr / denom,
        "well_term": total_well_term / denom,

        "loss_for_log": total_loss_for_log / denom,
        "attr_loss_for_log": total_attr_for_log / denom,
        "well_term_for_log": total_well_term_for_log / denom,

        "mse_for_log": total_mse_for_log / denom,
        "mse": total_mse_for_log / denom,


        "recon_loss_raw": total_recon_raw / denom,
        "recon_term": total_recon_term / denom,

        "kl": total_kl / denom,
        "kl_w": total_kl_w / denom,

        "physics_loss": total_phys / denom,

        "well_loss": total_well_loss / denom,
        "lambda_well": float(lambda_well),

        "lat": total_lat / denom,
        "lat_pairs": int(total_lat_pairs),

        # ✅ NEW
        "gate_reg": total_gate_reg / denom,

        "_tau": tau_now,
        "_fs_eff": float(fs_eff),
        "_dt_eff": float(dt_eff),
        "_total_samples": int(total_samples),
        "_rhob_bad": bool(rhob_bad),
    }

    ret.setdefault("report_loss", ret["loss_for_log"])
    ret.setdefault("extra_loss", 0.0)
    return ret



@torch.no_grad()
def eval_epoch_vaim(
    model, loader, device,
    physics_loss_fn=None,
    denormalize_fn=None,
    beta_kl: float = 0.0,
    temp_scale=None,   # 保留接口兼容，但联合t版不再使用
    lambda_recon: float = 0.02,
    phys_norm=None,
    y_mean_t=None, y_std_t=None,
    eval_Tmc: int = 8,
    lambda_lat: float = 0.05,
    lambda_well: float = 0.0,
    warm_lat_ep: int = 8,
    lat_max_gap: int = 8,
    dt: float = 0.001,
    epoch_idx: int = 1,
    lambda_vaim: float = 0.10,
    rhob_std_thresh: float = 1e-6,
    rhob_check_every: int = 200,
    desc: str = "Validation",
    shift_pack: dict = None,
):
    import torch
    import torch.nn.functional as F
    import numpy as np
    from tqdm import tqdm
    from sklearn.metrics import r2_score

    # dt_eff / fs_eff
    ds_local = getattr(loader, "dataset", None)
    time_stride = int(getattr(ds_local, "time_stride", 1)) if ds_local is not None else 1
    if time_stride < 1:
        time_stride = 1
    dt_eff = float(dt) * float(time_stride)
    fs_eff = 1.0 / dt_eff

    # shifters
    if shift_pack is None:
        shift_pack = getattr(train_epoch_vaim, "_shift_pack", None)
    shift_total = shift_pack["total"] if shift_pack is not None else None
    shift_attr  = shift_pack["attr"]  if shift_pack is not None else None
    shift_well  = shift_pack["well"]  if shift_pack is not None else None

    def _finite_or_report(t: torch.Tensor, name: str, batch_tag: str):
        bad = ~torch.isfinite(t)
        if bad.any():
            cnt = int(bad.sum().item())
            print(f"[EVAL][WARN] {batch_tag}:{name} has {cnt} non-finite -> sanitized.", flush=True)
            t = torch.nan_to_num(t, nan=0.0, posinf=1e6, neginf=-1e6)
        return t

    # denorm
    _warned_denorm = False
    _Y_mean = None
    _Y_std = None
    if (y_mean_t is not None) and (y_std_t is not None):
        _Y_mean = torch.as_tensor(y_mean_t, device=device, dtype=torch.float32).view(1, 1, -1)
        _Y_std  = torch.as_tensor(y_std_t,  device=device, dtype=torch.float32).view(1, 1, -1)

    def denorm_t(z: torch.Tensor) -> torch.Tensor:
        nonlocal _warned_denorm
        if (_Y_mean is not None) and (_Y_std is not None):
            if z.dim() == 2:
                return z * _Y_std.view(1, -1).to(z.dtype) + _Y_mean.view(1, -1).to(z.dtype)
            return z * _Y_std.to(z.dtype) + _Y_mean.to(z.dtype)
        if denormalize_fn is not None:
            out = denormalize_fn(z)
            if torch.is_tensor(out):
                return out
            if not _warned_denorm:
                print("[EVAL][DENORM][WARN] denormalize_fn returned non-torch; recommend y_mean_t/y_std_t.", flush=True)
                _warned_denorm = True
        if not _warned_denorm:
            print("[EVAL][DENORM][WARN] No y_mean_t/y_std_t; denorm is identity.", flush=True)
            _warned_denorm = True
        return z

    # extract center line seismic
    # returns:
    #   X_centerline_seq : (B,win,A)
    #   X_center         : (B,A)
    def _extract_centerline_and_center(X: torch.Tensor, A_hint: int = None):
        def _slice_channels(x: torch.Tensor) -> torch.Tensor:
            if A_hint is None:
                return x
            A = int(A_hint)
            if A <= 0:
                return x
            if x.dim() >= 2 and x.size(1) > A:
                return x[:, :A, ...].contiguous()
            return x

        B = int(X.shape[0])

        if X.dim() == 2:
            if A_hint is None or int(A_hint) <= 0:
                raise ValueError("X is 2D [B,A*win] but A_hint not provided.")
            A_hint = int(A_hint)
            in_dim = int(X.shape[1])
            if in_dim % A_hint != 0:
                raise ValueError(f"X.shape[1]={in_dim} not divisible by A_hint={A_hint}")
            win = in_dim // A_hint
            X_centerline = X.reshape(B, A_hint, win).contiguous()          # (B,A,win)
            X_center = X_centerline[:, :, win // 2].contiguous()           # (B,A)
            X_centerline_seq = X_centerline.transpose(1, 2).contiguous()   # (B,win,A)
            return X_centerline_seq, X_center

        if X.dim() == 3:
            X_centerline = _slice_channels(X.contiguous())                  # (B,A,win)
            X_center = X_centerline[:, :, X_centerline.shape[-1] // 2].contiguous()
            X_centerline_seq = X_centerline.transpose(1, 2).contiguous()   # (B,win,A)
            return X_centerline_seq, X_center

        if X.dim() == 4:
            lc = int(X.shape[2])
            X_centerline = X[:, :, lc // 2, :].contiguous()                # (B,C,win)
            X_centerline = _slice_channels(X_centerline)
            X_center = X_centerline[:, :, X_centerline.shape[-1] // 2].contiguous()
            X_centerline_seq = X_centerline.transpose(1, 2).contiguous()   # (B,win,A)
            return X_centerline_seq, X_center

        raise ValueError(f"Unexpected X.dim={X.dim()} shape={tuple(X.shape)}")

    # LAT eval
    def _lat_loss_eval(pred: torch.Tensor, X: torch.Tensor, metas,
                       lambda_lat: float, warm_lat_ep: int, epoch_idx: int,
                       lat_max_gap: int = 8):
        if (lambda_lat <= 0.0) or (int(epoch_idx) < int(warm_lat_ep)):
            return pred.new_tensor(0.0), 0

        B = int(pred.shape[0])
        C = int(pred.shape[-1])

        edge_w_line = pred.new_ones((B, 1, 1))
        try:
            if torch.is_tensor(X) and X.dim() == 4:
                win = int(X.shape[-1])
                xc = X[..., win // 2]
                gl = xc[:, :, 1:] - xc[:, :, :-1]
                gl_mag = gl.abs().mean(dim=1, keepdim=True).mean(dim=-1, keepdim=True)
                edge_alpha = 8.0
                edge_w_line = torch.exp(-edge_alpha * gl_mag).clamp(0.15, 1.0)
        except Exception:
            edge_w_line = pred.new_ones((B, 1, 1))

        groups = {}
        for i, m in enumerate(metas):
            if not (isinstance(m, (list, tuple)) and len(m) >= 3):
                continue
            l_, t_, tau_ = int(m[0]), int(m[1]), int(m[2])
            groups.setdefault((t_, tau_), []).append((l_, i))

        lat_terms = []
        lat_pairs = 0
        max_gap = int(lat_max_gap) if lat_max_gap is not None else 8
        if max_gap < 1:
            max_gap = 1

        for _, lst in groups.items():
            if len(lst) < 3:
                continue
            lst.sort(key=lambda x: x[0])

            seg = [lst[0]]
            for (l_i, idx_i) in lst[1:]:
                l_prev = seg[-1][0]
                if abs(int(l_i) - int(l_prev)) <= max_gap:
                    seg.append((l_i, idx_i))
                else:
                    if len(seg) >= 3:
                        idxs = [ii for (_, ii) in seg]
                        p = pred[idxs]                                 # (K,win,3)
                        d2 = (p[2:] - 2.0 * p[1:-1] + p[:-2])          # (K-2,win,3)
                        w_edge = edge_w_line[idxs][1:-1]               # (K-2,1,1)
                        eps = 1e-3
                        lat_terms.append((w_edge * torch.sqrt(d2 * d2 + eps)).mean())
                        lat_pairs += int(d2.shape[0])
                    seg = [(l_i, idx_i)]

            if len(seg) >= 3:
                idxs = [ii for (_, ii) in seg]
                p = pred[idxs]
                d2 = (p[2:] - 2.0 * p[1:-1] + p[:-2])
                w_edge = edge_w_line[idxs][1:-1]
                eps = 1e-3
                lat_terms.append((w_edge * torch.sqrt(d2 * d2 + eps)).mean())
                lat_pairs += int(d2.shape[0])

        if len(lat_terms) == 0:
            return pred.new_tensor(0.0), 0

        lat_raw = torch.stack(lat_terms).mean()
        lat_term = float(lambda_lat) * lat_raw
        lat_term = torch.nan_to_num(lat_term, nan=0.0, posinf=0.0, neginf=0.0)
        return lat_term, int(lat_pairs)

    model.eval()

    total_samples = 0
    rhob_bad = False
    _warned_rhob_bad = False

    # RAW sums
    sum_loss = 0.0
    sum_attr = 0.0
    sum_mse_for_log = 0.0
    sum_recon_raw = 0.0
    sum_recon_term = 0.0
    sum_kl = 0.0
    sum_kl_w = 0.0
    sum_phys = 0.0
    sum_lat = 0.0
    sum_lat_pairs = 0
    sum_well_loss = 0.0
    sum_well_term = 0.0
    sum_gate_reg = 0.0   # ✅ NEW

    # FOR_LOG sums
    sum_loss_for_log = 0.0
    sum_attr_for_log = 0.0
    sum_well_term_for_log = 0.0

    all_preds = []
    all_targets = []
    all_metas = []

    chan_weight = torch.tensor([1.0, 1.0, 12.0], device=device).view(1, 1, -1)
    progress_bar = tqdm(loader, desc=desc)

    for it, batch in enumerate(progress_bar):
        if len(batch) == 4:
            X, y, y_bl, metas = batch
        else:
            X, y, metas = batch
            y_bl = None

        nonblock = (device.type == "cuda")
        X = X.to(device, non_blocking=nonblock)
        y = y.to(device, non_blocking=nonblock)                  # (B,win,3)
        y_bl = y_bl.to(device, non_blocking=nonblock) if y_bl is not None else None

        if y_bl is not None:
            y_bl = torch.nan_to_num(y_bl, nan=0.0, posinf=0.0, neginf=0.0)
            y_bl = torch.clamp(y_bl, min=-8.0, max=8.0)

        B = int(X.shape[0])
        total_samples += B

        mu_sum = None

        loss_sum = attr_sum = mse_log_sum = vaim_sum = 0.0
        recon_raw_sum = recon_term_sum = kl_sum = kl_w_sum = 0.0
        phys_sum = lat_sum = 0.0
        lat_pairs_sum = 0
        well_loss_sum = well_term_sum = 0.0
        gate_reg_sum = 0.0   # ✅ NEW

        for k in range(int(eval_Tmc)):
            try:
                out = model(X, return_kl=True)
            except TypeError:
                out = model(X)

            if not isinstance(out, (tuple, list)):
                raise RuntimeError(f"[EVAL] Expected tuple/list model output, got type={type(out)}")

            extra = None
            if len(out) >= 5:
                mu_attr, chol_params, d_rec, kl, extra = out[:5]
            elif len(out) >= 4:
                mu_attr, chol_params, d_rec, kl = out[:4]
            else:
                raise RuntimeError(
                    "[EVAL] Expected model output like "
                    "(mu_attr, chol_params, d_rec, kl[, extra]), "
                    f"but got len={len(out)}"
                )

            batch_tag = f"it{it}/mc{k}"
            mu_attr = _finite_or_report(mu_attr, "pred", batch_tag)
            y_safe  = _finite_or_report(y, "target", batch_tag)
            chol_params = _finite_or_report(chol_params, "chol_params", batch_tag)

            L_attr = build_scale_tril_3x3(chol_params)

            C = int(mu_attr.shape[-1])
            W = int(mu_attr.shape[1])

            # RHOB diagnostic uses only well-labelled samples.
            well_mask_list = [bool(m[3]) if (isinstance(m, (list, tuple)) and len(m) >= 4) else False
                              for m in metas]
            mask = torch.as_tensor(well_mask_list, dtype=torch.bool, device=mu_attr.device)
            if (not rhob_bad) and bool(mask.any()) and (k == 0) and ((it < 3) or ((it % int(rhob_check_every) == 0) and (it > 0))):
                try:
                    y_phys = denorm_t(y_safe[mask])
                    if torch.is_tensor(y_phys) and (y_phys.dim() == 3) and (y_phys.size(-1) >= 3):
                        rh_std = float(y_phys[..., 2].detach().float().std().cpu().item())
                        if rh_std < float(rhob_std_thresh):
                            rhob_bad = True
                            if not _warned_rhob_bad:
                                print(
                                    f"[EVAL][RHOB][AUTO] degenerate RHOB: std={rh_std:.3e} < {float(rhob_std_thresh):.3e}. "
                                    f"Mask RHOB in attr/vaim/well/lat/physics.",
                                    flush=True
                                )
                                _warned_rhob_bad = True
                except Exception:
                    pass

            chan_mask = mu_attr.new_ones((1, 1, C))
            if (C >= 3) and rhob_bad:
                chan_mask[..., 2] = 0.0

            pred_m = mu_attr * chan_mask
            y_m    = y_safe * chan_mask
            y_bl_m = (y_bl * chan_mask) if (y_bl is not None and torch.is_tensor(y_bl) and y_bl.shape == y_safe.shape) else y_bl

            w = chan_weight
            if w.shape[-1] != C:
                w = torch.ones((1, 1, C), device=device, dtype=mu_attr.dtype)
            w = w * chan_mask
            den_w = (w.sum() + 1e-12)

            # Explicit well mask: nonwell synthetic Mod labels are not used in
            # supervised validation loss; nonwell full-grid diagnostics are reported separately.
            if bool(mask.any()):
                err_w = pred_m[mask] - y_m[mask]
                mse_for_log = (((err_w ** 2) * w).sum(dim=(1, 2)) / (float(W) * den_w)).mean()
                df_use = float(getattr(model, "student_df", 6.0))
                attr_loss = multivariate_student_t_nll(
                    y=y_m[mask], mu=pred_m[mask], scale_tril=L_attr[mask],
                    nu=df_use, reduction="mean"
                )
            else:
                mse_for_log = mu_attr.new_tensor(0.0)
                attr_loss = mu_attr.new_tensor(0.0)

            # ---------------------------
            # ✅ gate entropy regularization (eval logging only)
            # ---------------------------
            gate_reg = mu_attr.new_tensor(0.0)
            if isinstance(extra, dict) and ("gate" in extra):
                gate = extra["gate"]   # [B,win,K]
                if torch.is_tensor(gate):
                    gate_safe = gate.clamp_min(1e-8)
                    gate_entropy = -(gate_safe * torch.log(gate_safe)).sum(dim=-1).mean()
                    gate_reg = -1e-3 * gate_entropy
                    gate_reg = torch.nan_to_num(gate_reg, nan=0.0, posinf=0.0, neginf=0.0)

            # recon
            loss_recon = mu_attr.new_tensor(0.0)
            recon_term = mu_attr.new_tensor(0.0)
            if d_rec is not None and torch.is_tensor(d_rec):
                A = int(d_rec.shape[-1])
                X_centerline_seq, _ = _extract_centerline_and_center(X, A_hint=A)
                if X_centerline_seq.size(-1) != A:
                    X_centerline_seq = X_centerline_seq[..., :A].contiguous()
                loss_recon = _recon_loss(d_rec, X_centerline_seq, aux=None, loss_type="student")
                recon_term = float(lambda_recon) * loss_recon


            # KL
            kl_term = kl.mean() if (torch.is_tensor(kl) and getattr(kl, "dim", lambda: 0)() > 0) else kl
            kl_term = kl_term if torch.is_tensor(kl_term) else mu_attr.new_tensor(float(kl_term))
            kl_term_w = float(beta_kl) * kl_term

            # physics
            loss_physics = mu_attr.new_tensor(0.0)
            if physics_loss_fn is not None:
                physics_loss_dict = physics_loss_fn(
                    pred=pred_m, target=y_m, kl_divergence=kl_term, seismic_input=X,
                    denormalize_fn=denorm_t, lowfreq_target=y_bl_m, well_mask=mask
                )
                misfit = physics_loss_dict.get("physics_misfit", None)
                prior  = physics_loss_dict.get("prior_loss", None)
                rp_raw = physics_loss_dict.get("rock_prior", None)
                gain_reg = physics_loss_dict.get("gain_regularization", mu_attr.new_tensor(0.0))
                ploss  = physics_loss_dict.get("physics_loss", None)

                raw_ok = (torch.is_tensor(misfit) and torch.is_tensor(prior))
                if not raw_ok:
                    loss_physics = ploss if torch.is_tensor(ploss) else mu_attr.new_tensor(0.0)
                else:
                    if (phys_norm is not None) and getattr(phys_norm, "inited", False):
                        misfit_n, prior_n, _, _ = phys_norm.normalize(misfit, prior)
                    else:
                        misfit_n, prior_n = misfit, prior

                    w_prior_rel = float(getattr(physics_loss_fn, "prior_weight", 0.0))
                    w_rp_rel    = float(getattr(physics_loss_fn, "rp_weight", 0.0))
                    w_phys      = float(getattr(physics_loss_fn, "physics_weight", 0.0))

                    rp_n = mu_attr.new_tensor(0.0)
                    if rp_raw is not None:
                        rp_n = torch.clamp(rp_raw, 0.0, 10.0)

                    w_avo_rel = float(getattr(physics_loss_fn, "avo_weight", 1.0))
                    physics_core = (w_avo_rel * misfit_n + w_prior_rel * prior_n
                                    + w_rp_rel * rp_n + 1e-3 * gain_reg)
                    loss_physics = w_phys * physics_core

                loss_physics = torch.nan_to_num(loss_physics, nan=0.0, posinf=0.0, neginf=0.0)

            # well
            well_loss = mu_attr.new_tensor(0.0)
            well_term = mu_attr.new_tensor(0.0)
            if float(lambda_well) > 0.0:
                well_mask_list = [m[3] if (isinstance(m, (list, tuple)) and len(m) >= 4) else False for m in metas]
                mask = torch.tensor(well_mask_list, dtype=torch.bool, device=mu_attr.device)
                well_cnt = int(mask.sum().item())
                if well_cnt > 0:
                    pm = pred_m[mask].contiguous()
                    ym = y_m[mask].contiguous()

                    base_well_w = torch.tensor([1.0, 1.0, 3.0], device=pm.device, dtype=pm.dtype).view(1, 1, -1)
                    if base_well_w.shape[-1] != C:
                        base_well_w = pm.new_ones((1, 1, C))
                    well_w = base_well_w * chan_mask
                    den_well = (well_w.sum() + 1e-12)

                    base_well = ((((pm - ym) ** 2) * well_w).sum(dim=(1, 2)) / (float(pm.shape[1]) * den_well)).mean()

                    shape_terms = []
                    groups = {}
                    for i in range(B):
                        if well_mask_list[i]:
                            l_, t_, tau_, _ = metas[i]
                            groups.setdefault((int(l_), int(t_)), []).append((int(tau_), i))
                    for (_, _), lst in groups.items():
                        if len(lst) < 2:
                            continue
                        lst.sort(key=lambda z: z[0])
                        idxs = [j for (_, j) in lst]
                        p_seq = pred_m[idxs]
                        y_seq = y_m[idxs]
                        dp = p_seq[1:] - p_seq[:-1]
                        dy = y_seq[1:] - y_seq[:-1]
                        shape_terms.append(F.smooth_l1_loss(dp, dy, reduction="mean", beta=0.5))
                    well_shape = torch.stack(shape_terms).mean() if len(shape_terms) > 0 else mu_attr.new_tensor(0.0)

                    well_loss = base_well + 0.3 * well_shape
                    well_term = float(lambda_well) * well_loss

            # lat
            lat_term, lat_pairs = _lat_loss_eval(
                pred=pred_m, X=X, metas=metas,
                lambda_lat=float(lambda_lat),
                warm_lat_ep=int(warm_lat_ep),
                epoch_idx=int(epoch_idx),
                lat_max_gap=int(lat_max_gap)
            )

            # total RAW
            loss_raw = attr_loss + gate_reg +  recon_term + kl_term_w + loss_physics + lat_term + well_term
            loss_raw = torch.nan_to_num(loss_raw, nan=0.0, posinf=0.0, neginf=0.0)

            if shift_total is not None:
                loss_for_log = shift_total.apply(loss_raw)
                attr_for_log = shift_attr.apply(attr_loss) if shift_attr is not None else loss_for_log
                well_for_log = shift_well.apply(well_term) if shift_well is not None else loss_for_log
            else:
                loss_for_log = torch.clamp(loss_raw, min=1e-3)
                attr_for_log = torch.clamp(attr_loss, min=1e-3)
                well_for_log = torch.clamp(well_term, min=0.0)

            loss_sum       += float(loss_raw.item())
            attr_sum       += float(attr_loss.item())
            mse_log_sum    += float(mse_for_log.item())
            recon_raw_sum  += float(loss_recon.item())
            recon_term_sum += float(recon_term.item())
            kl_sum         += float(kl_term.item())
            kl_w_sum       += float(kl_term_w.item())
            phys_sum       += float(loss_physics.item())
            lat_sum        += float(lat_term.item())
            lat_pairs_sum  += int(lat_pairs)
            well_loss_sum  += float(well_loss.item())
            well_term_sum  += float(well_term.item())
            gate_reg_sum   += float(gate_reg.item())   # ✅ NEW

            mu_sum = pred_m if (mu_sum is None) else (mu_sum + pred_m)

        invT = 1.0 / float(eval_Tmc)
        mu_mean = mu_sum * invT

        loss_mc       = loss_sum * invT
        attr_mc       = attr_sum * invT
        mse_log_mc    = mse_log_sum * invT
        recon_raw_mc  = recon_raw_sum * invT
        recon_term_mc = recon_term_sum * invT
        kl_mc         = kl_sum * invT
        kl_w_mc       = kl_w_sum * invT
        phys_mc       = phys_sum * invT
        lat_mc        = lat_sum * invT
        lat_pairs_mc  = int(round(lat_pairs_sum * invT))
        well_loss_mc  = well_loss_sum * invT
        well_term_mc  = well_term_sum * invT
        gate_reg_mc   = gate_reg_sum * invT   # ✅ NEW

        loss_raw_t = torch.as_tensor(loss_mc, device=device, dtype=torch.float32)
        attr_raw_t = torch.as_tensor(attr_mc, device=device, dtype=torch.float32)
        well_raw_t = torch.as_tensor(well_term_mc, device=device, dtype=torch.float32)

        if shift_total is not None:
            loss_for_log_mc = float(shift_total.apply(loss_raw_t).item())
            attr_for_log_mc = float(shift_attr.apply(attr_raw_t).item()) if shift_attr is not None else loss_for_log_mc
            well_for_log_mc = float(shift_well.apply(well_raw_t).item()) if shift_well is not None else float(max(0.0, well_term_mc))
        else:
            loss_for_log_mc = float(max(1e-3, loss_mc))
            attr_for_log_mc = float(max(1e-3, attr_mc))
            well_for_log_mc = float(max(0.0, well_term_mc))

        sum_loss        += loss_mc * B
        sum_attr        += attr_mc * B
        sum_mse_for_log += mse_log_mc * B
        sum_recon_raw   += recon_raw_mc * B
        sum_recon_term  += recon_term_mc * B
        sum_kl          += kl_mc * B
        sum_kl_w        += kl_w_mc * B
        sum_phys        += phys_mc * B
        sum_lat         += lat_mc * B
        sum_lat_pairs   += lat_pairs_mc
        sum_well_loss   += well_loss_mc * B
        sum_well_term   += well_term_mc * B
        sum_gate_reg    += gate_reg_mc * B   # ✅ NEW

        sum_loss_for_log      += loss_for_log_mc * B
        sum_attr_for_log      += attr_for_log_mc * B
        sum_well_term_for_log += well_for_log_mc * B

        all_preds.append(mu_mean.detach().cpu())     # (B,win,3)
        all_targets.append(y.detach().cpu())         # (B,win,3)
        all_metas.extend(list(metas))

        progress_bar.set_postfix({
            "val_loss": f"{loss_for_log_mc:.4f}",
            "attr": f"{attr_for_log_mc:.4f}",
            "gate": f"{gate_reg_mc:.4f}",   # ✅ NEW
            "recon": f"{recon_term_mc:.4f}",
            "β·kl": f"{kl_w_mc:.4f}",
            "phys": f"{phys_mc:.4f}",
            "lat": f"{lat_mc:.4f}",
            "well": f"{well_for_log_mc:.4f}",
            "rhob_bad": bool(rhob_bad),
        })

    # R2（flatten sequence）
    all_preds_t = torch.cat(all_preds, dim=0)
    all_targets_t = torch.cat(all_targets, dim=0)
    P = all_preds_t.numpy()
    T = all_targets_t.numpy()

    P2 = P.reshape(-1, P.shape[-1])
    T2 = T.reshape(-1, T.shape[-1])

    mask_np = np.isfinite(P2).all(axis=1) & np.isfinite(T2).all(axis=1)
    kept = int(mask_np.sum())
    if kept >= 8:
        if (P2.shape[1] >= 3) and rhob_bad:
            r2 = float(r2_score(T2[mask_np, :2], P2[mask_np, :2], multioutput="uniform_average"))
        else:
            r2 = float(r2_score(T2[mask_np], P2[mask_np], multioutput="uniform_average"))
    else:
        r2 = float("nan")

    tau_now = None

    denom = max(1, int(total_samples))

    ret = {
        "loss": sum_loss / denom,
        "attr_loss": sum_attr / denom,
        "mse_for_log": sum_mse_for_log / denom,
        "mse": sum_mse_for_log / denom,
        "recon_loss_raw": sum_recon_raw / denom,
        "recon_term": sum_recon_term / denom,
        "kl": sum_kl / denom,
        "kl_w": sum_kl_w / denom,
        "physics_loss": sum_phys / denom,
        "well_loss": sum_well_loss / denom,
        "well_term": sum_well_term / denom,
        "lambda_well": float(lambda_well),
        "lat": sum_lat / denom,
        "lat_pairs": int(sum_lat_pairs),
        "r2": float(r2),

        "loss_for_log": sum_loss_for_log / denom,
        "attr_loss_for_log": sum_attr_for_log / denom,
        "well_term_for_log": sum_well_term_for_log / denom,

        # ✅ NEW
        "gate_reg": sum_gate_reg / denom,

        "predictions": all_preds_t,
        "targets": all_targets_t,
        "metas": all_metas,

        "_tau": tau_now,
        "_eval_Tmc": int(eval_Tmc),
        "_dt_eff": float(dt_eff),
        "_fs_eff": float(fs_eff),
        "_rhob_bad": bool(rhob_bad),
    }

    ret.setdefault("report_loss", ret["loss_for_log"])
    ret.setdefault("extra_loss", 0.0)
    return ret






# ====================== Plots ======================
def _ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True); return p

def plot_training_curves(train_history, val_history, out_dir, beta_kl=1.0):
    import os, math
    from pathlib import Path
    import matplotlib.pyplot as plt

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(train_history) + 1)

    def _get(x, keys, default=float("nan")):
        for k in keys:
            if k in x and x[k] is not None:
                try:
                    v = float(x[k])
                    return v
                except Exception:
                    pass
        return float(default)

    def _safe(v):
        try:
            v = float(v)
        except Exception:
            return float("nan")
        return v if math.isfinite(v) else float("nan")

    def safe_div(a, b, eps=1e-12):
        a = _safe(a); b = _safe(b)
        if (not math.isfinite(a)) or (not math.isfinite(b)):
            return float("nan")
        if abs(b) < eps:
            return float("nan")
        return a / b

    # -----------------------
    # 1) Raw metrics (train/val same coordinate)
    # -----------------------
    tr_loss_raw = [_get(x, ["loss"]) for x in train_history]
    va_loss_raw = [_get(x, ["loss"]) for x in val_history]

    tr_mse = [_get(x, ["mse", "mse_for_log", "recon", "recon_mse"]) for x in train_history]
    va_mse = [_get(x, ["mse", "mse_for_log", "recon", "recon_mse"]) for x in val_history]

    tr_phys = [_get(x, ["physics_loss"]) for x in train_history]
    va_phys = [_get(x, ["physics_loss"]) for x in val_history]

    tr_kl = [_get(x, ["kl"]) for x in train_history]

    # well term (the one added into total loss)
    tr_well_raw = [_get(x, ["well_term", "well_loss"]) for x in train_history]
    va_well_raw = [_get(x, ["well_term", "well_loss"]) for x in val_history]

    va_r2 = [_get(x, ["r2"], default=float("nan")) for x in val_history]

    # -----------------------
    # 2) Display metrics (optional, for visualization only)
    #   - prefer *_for_log if exists, else fallback to raw
    # -----------------------
    tr_loss_disp = [_get(x, ["loss_for_log", "report_loss", "loss"]) for x in train_history]
    va_loss_disp = [_get(x, ["loss_for_log", "report_loss", "loss"]) for x in val_history]

    tr_well_disp = [_get(x, ["well_term_for_log", "well_term", "well_loss"]) for x in train_history]
    va_well_disp = [_get(x, ["well_term_for_log", "well_term", "well_loss"]) for x in val_history]

    # -----------------------
    # 3) Ratios (use RAW denom to avoid fake spikes)
    # -----------------------
    denom = tr_loss_raw  # IMPORTANT: raw

    # recon term: prefer recon_term; fallback to mse
    tr_recon_term = [
        _get(x, ["recon_term", "recon_loss_raw", "recon", "mse"], default=float("nan"))
        for x in train_history
    ]

    # KL weight: prefer kl_w if already weighted, else beta_kl * kl
    tr_kl_w = []
    for x in train_history:
        v = _get(x, ["kl_w"], default=float("nan"))
        if math.isfinite(v):
            tr_kl_w.append(v)
        else:
            tr_kl_w.append(beta_kl * _get(x, ["kl"], default=float("nan")))

    recon_r = [safe_div(tr_recon_term[i], denom[i]) for i in range(len(train_history))]
    phys_r  = [safe_div(tr_phys[i],       denom[i]) for i in range(len(train_history))]
    kl_r    = [safe_div(tr_kl_w[i],       denom[i]) for i in range(len(train_history))]
    well_r  = [safe_div(tr_well_raw[i],   denom[i]) for i in range(len(train_history))]

    # -----------------------
    # 4) Plot
    # -----------------------
    plt.figure(figsize=(18, 12))

    # (1) Total Loss
    plt.subplot(2, 4, 1)
    plt.plot(epochs, tr_loss_disp, "b-", label="Train (display)")
    plt.plot(epochs, va_loss_disp, "r-", label="Val (display)")
    plt.title("Total Loss (display)")
    plt.grid(alpha=0.3); plt.legend()
    plt.xlabel("Epoch"); plt.ylabel("Loss")

    # (2) MSE
    plt.subplot(2, 4, 2)
    plt.plot(epochs, tr_mse, "b-", label="Train")
    plt.plot(epochs, va_mse, "r-", label="Val")
    plt.title("MSE (raw)")
    plt.grid(alpha=0.3); plt.legend()
    plt.xlabel("Epoch")

    # (3) Physics Loss
    plt.subplot(2, 4, 3)
    plt.plot(epochs, tr_phys, color="orange", label="Train")
    plt.plot(epochs, va_phys, color="red", label="Val")
    plt.title("Physics Loss (raw)")
    plt.grid(alpha=0.3); plt.legend()
    plt.xlabel("Epoch")

    # (4) KL raw
    plt.subplot(2, 4, 4)
    plt.plot(epochs, tr_kl, "g-")
    plt.title("KL (raw)")
    plt.grid(alpha=0.3)
    plt.xlabel("Epoch")

    # (5) Well Term
    plt.subplot(2, 4, 5)
    plt.plot(epochs, tr_well_disp, color="purple", label="Train (display)")
    plt.plot(epochs, va_well_disp, color="magenta", label="Val (display)")
    plt.title("Well Term (display)")
    plt.grid(alpha=0.3); plt.legend()
    plt.xlabel("Epoch")

    # (6) Val R²
    plt.subplot(2, 4, 6)
    plt.plot(epochs, va_r2, color="orange")
    plt.title("Val R²")
    plt.grid(alpha=0.3)
    plt.xlabel("Epoch")

    # (7) Ratios (RAW denom)
    plt.subplot(2, 4, 7)
    plt.plot(epochs, recon_r, "b-", label="ReconTerm/Loss(raw)")
    plt.plot(epochs, phys_r,  color="orange", label="Physics/Loss(raw)")
    plt.plot(epochs, kl_r,    "g-", label="β·KL/Loss(raw)")
    plt.plot(epochs, well_r,  color="purple", label="WellTerm/Loss(raw)")
    plt.title("Loss Ratios (RAW denom)")
    plt.grid(alpha=0.3); plt.legend()
    plt.xlabel("Epoch")

    # (8) LR + tau
    plt.subplot(2, 4, 8)
    lr_main = [x.get("_lr_main", x.get("_lr", None)) for x in train_history]
    lr_phys = [x.get("_lr_phys", None) for x in train_history]
    has_main = any(v is not None for v in lr_main)
    has_phys = any(v is not None for v in lr_phys)

    if has_main:
        plt.plot(epochs, [v if v is not None else float("nan") for v in lr_main], "-", label="Main LR")
    if has_phys:
        plt.plot(epochs, [v if v is not None else float("nan") for v in lr_phys], "-", label="Physics LR")

    plt.title("Learning Rate")
    plt.grid(alpha=0.3)
    plt.xlabel("Epoch")
    if has_main or has_phys:
        plt.legend()

    ax2 = plt.gca().twinx()
    tau_vp   = [x.get("tau_vp", float("nan")) for x in train_history]
    tau_vs   = [x.get("tau_vs", float("nan")) for x in train_history]
    tau_rhob = [x.get("tau_rhob", float("nan")) for x in train_history]
    ax2.plot(epochs, tau_vp,   ":", label="τ_VP")
    ax2.plot(epochs, tau_vs,   ":", label="τ_VS")
    ax2.plot(epochs, tau_rhob, ":", label="τ_RHOB")
    ax2.set_ylabel("Temp τ")
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(out_dir, "training_curves_with_physics.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("[SAVE]", out_path)




def _build_windows_25d(ds, l: int, t: int, tau_list, line_ctx: int = None):
    """
    return:
      Xb: torch.FloatTensor [T_eff, A_sel, line_ctx, win] (标准化后)
      tau_axis: np.int64 [T_eff]  (就是 tau_list)
      ang_idx: np.int64 [A_sel]
      ls_idx:  np.int64 [line_ctx]
    """
    import numpy as np
    import torch

    L, Tn, A_all, N_all = ds.stack.shape
    win = int(ds.win)
    h = win // 2

    # -------- line_ctx ----------
    if line_ctx is None:
        line_ctx = int(getattr(ds, "line_ctx", 1))
    line_ctx = max(1, line_ctx)
    r = line_ctx // 2

    # 预先构造 ls（对所有 tau 一样）
    l0 = max(0, l - r)
    l1 = min(L - 1, l + r)
    ls = list(range(l0, l1 + 1))
    while len(ls) < line_ctx:
        if ls[0] > 0:
            ls = [ls[0] - 1] + ls
        elif ls[-1] < L - 1:
            ls = ls + [ls[-1] + 1]
        else:
            ls = [ls[0]] * line_ctx
            break
    if len(ls) > line_ctx:
        mid = len(ls) // 2
        half = line_ctx // 2
        ls = ls[mid - half: mid - half + line_ctx]
    ls_idx = np.asarray(ls, dtype=np.int64)

    # -------- angles_idx -> array ----------
    ang = getattr(ds, "angles_idx", None)
    if ang is None:
        ang_idx = np.arange(A_all, dtype=np.int64)
    elif isinstance(ang, slice):
        ang_idx = np.arange(A_all, dtype=np.int64)[ang]
    else:
        ang_idx = np.asarray(ang, dtype=np.int64).reshape(-1)
    A_sel = int(ang_idx.size)

    # -------- 标准化参数对齐角度子集 ----------
    X_mean_sel = np.asarray(ds.X_mean, dtype=np.float32).reshape(-1)[ang_idx]  # (A_sel,)
    X_std_sel  = np.asarray(ds.X_std,  dtype=np.float32).reshape(-1)[ang_idx]  # (A_sel,)
    Xm = X_mean_sel.reshape(A_sel, 1, 1)  # (A_sel,1,1)
    Xs = X_std_sel.reshape(A_sel, 1, 1)   # (A_sel,1,1)

    # SAME preprocessing as training (including line differences & time position).
    X_list = []
    for tau in tau_list:
        Xpatch = ds._get_x_patch_25d(int(l), int(t), int(tau))
        if ds.X_mean.ndim == 2:
            Xn = (Xpatch - ds.X_mean[:, None, :]) / ds.X_std[:, None, :]
        else:
            Xn = (Xpatch - ds.X_mean[:, None, None]) / ds.X_std[:, None, None]
        X_list.append(torch.from_numpy(Xn.astype(np.float32)).float())
    Xb = torch.stack(X_list, 0)
    return Xb, np.asarray(tau_list, dtype=np.int64), ang_idx, ls_idx


def denorm_np(arr_torch, ds):
    arr = arr_torch.detach().cpu().numpy()
    return arr * ds.Y_std[None,:] + ds.Y_mean[None,:]

def r2_1d(y_true, y_pred, eps=1e-12):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    if ss_tot < eps:
        return np.nan
    return 1.0 - ss_res / ss_tot

def plot_parity_and_residuals(y_true, y_pred, out_dir, tag="val", max_points=200_000):
    """
    修复版：自动过滤 NaN/Inf，必要时随机抽样避免卡死；每通道画散点+y=x+拟合线、
    并输出残差直方图和Q-Q。
    """
    import os, numpy as np, matplotlib.pyplot as plt
    from scipy import stats as _stats
    os.makedirs(out_dir, exist_ok=True)
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    assert y_true.shape == y_pred.shape, f"shape mismatch: {y_true.shape} vs {y_pred.shape}"
    mask = np.isfinite(y_true).all(axis=1) & np.isfinite(y_pred).all(axis=1)
    yt, yp = y_true[mask], y_pred[mask]
    if yt.shape[0] == 0:
        print("[WARN] parity: no finite samples after filtering"); return
    # 抽样
    if yt.shape[0] > max_points:
        idx = np.random.default_rng(123).choice(yt.shape[0], size=max_points, replace=False)
        yt, yp = yt[idx], yp[idx]
    labs = ["VP","VS","RHOB"]

    # --- Parity
    plt.figure(figsize=(12,4))
    for i in range(3):
        ax = plt.subplot(1,3,i+1)
        ax.scatter(yt[:,i], yp[:,i], s=4, alpha=.35)
        mn = float(min(yt[:,i].min(), yp[:,i].min())); mx = float(max(yt[:,i].max(), yp[:,i].max()))
        ax.plot([mn,mx],[mn,mx], 'k-', lw=1.5)
        k,b,r,_,_ = _stats.linregress(yt[:,i], yp[:,i])
        ax.plot([mn,mx],[k*mn+b, k*mx+b], 'r--', lw=1.2)
        ax.set_title(f"{labs[i]}  R²={r**2:.3f}")
        ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"parity_{tag}.png"), dpi=250, bbox_inches='tight'); plt.close()

    # --- Residuals + Q-Q
    res = yp - yt
    plt.figure(figsize=(12,6))
    for i in range(3):
        ax = plt.subplot(2,3,i+1); ax.hist(res[:,i], bins=50, alpha=.9); ax.set_title(f"{labs[i]} Residual"); ax.grid(alpha=.3)
        ax2 = plt.subplot(2,3,3+i+1); _stats.probplot(res[:,i], dist="norm", plot=ax2); ax2.set_title(f"{labs[i]} Q-Q"); ax2.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"residuals_{tag}.png"), dpi=250, bbox_inches='tight'); plt.close()


def plot_well_nonwell_box(
    y_true, y_pred, out_dir, tag="val",
    well_flags=None,                      # [N] bool，可为空
    coords=None, wells_set=None,          # coords: [(l,t,tau), ...]；wells_set: {(l,t), ...}
    dist_bins=(0, 1, 3, 6, 999)           # 0:井点；(0,1]:近井；(1,3]…；>6:远井
):
    import numpy as np, os, matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    labs = ["VP","VS","RHOB"]
    res = np.abs(y_pred - y_true)   # [N,3]

    def _save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}_{tag}.png"), dpi=240, bbox_inches="tight")
        plt.close(fig)

    # 情况 A：well_flags 可用 → 兼容你原来的风格
    if (well_flags is not None) and (np.unique(well_flags).size > 1):
        wf = np.asarray(well_flags, dtype=bool)
        fig = plt.figure(figsize=(12,4))
        for i in range(3):
            ax = plt.subplot(1,3,i+1)
            ax.boxplot([res[wf,i], res[~wf,i]], tick_labels=["Well","Non-well"], showfliers=False)
            ax.set_title(f"|Residual| {labs[i]}"); ax.grid(alpha=.3)
        _save(fig, "well_vs_nonwell_box")
        return

    # 情况 B：根据距离到井位分箱
    if (coords is not None) and (wells_set is not None) and (len(wells_set) > 0):
        wells_set = set((int(l),int(t)) for (l,t) in wells_set)
        d_all = []
        for (l,t,_) in coords:
            d = min(abs(l-wl)+abs(t-wt) for (wl,wt) in wells_set)  # L1 距离足够稳定
            d_all.append(d)
        d_all = np.asarray(d_all)
        # 分箱
        names, groups = [], []
        prev = -1
        for b in dist_bins:
            if prev < 0:
                mask = (d_all == 0)
                names.append("Well")
            else:
                mask = (d_all > prev) & (d_all <= b)
                names.append(f"( {prev}, {b} ]")
            groups.append(mask)
            prev = b

        fig = plt.figure(figsize=(14,4))
        for i in range(3):
            ax = plt.subplot(1,3,i+1)
            ax.boxplot([res[g,i] for g in groups], tick_labels=names, showfliers=False)
            ax.set_title(f"|Residual| {labs[i]} by distance to wells"); ax.grid(alpha=.3)
        _save(fig, "residual_box_by_dist")
        return

    # 情况 C：最后兜底——整体残差直方图
    fig = plt.figure(figsize=(12,4))
    for i in range(3):
        ax = plt.subplot(1,3,i+1); ax.hist(res[:,i], bins=40, alpha=.85)
        ax.set_title(f"{labs[i]} |Residual|"); ax.grid(alpha=.3)
    _save(fig, "residual_hist_fallback")


def enable_dropout_only(m):
    import torch.nn as nn
    for mod in m.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            mod.train()


@torch.no_grad()
def mc_predict_loader(model, loader, device, T: int = 20, temp_scale=None,
                      df: float = 4.0,
                      return_scale: bool = False,
                      dropout_only: bool = True):
    """
    MC 预测（中心点兼容版，适配联合 Student-t + sequence 输出）

    返回：
      mean_n:     (N,3) 标准化空间均值（取 win 中心点）
      std_pred_n: (N,3) 标准化空间预测总 std（epi + aleatoric）
    若 return_scale=True，额外返回：
      scale_n:    (N,3) 标准化空间条件后验 std（取联合协方差对角线开方）

    当前模型输出约定：
      mu:          (B, win, 3)
      chol_params: (B, win, 6)
      d_rec:       (B, win, A)
      kl:          scalar / tensor

    说明：
      - 这里只取中心时间位置 t0 = win//2
      - 联合 Student-t 的 aleatoric 方差：
            Var_t = Sigma * df/(df-2)
        这里对每个通道取协方差对角线
    """
    import torch
    import torch.nn as nn

    def _enable_dropout_only(m):
        for mod in m.modules():
            if isinstance(mod, (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
                mod.train()

    was_train = model.training
    if dropout_only:
        model.eval()
        _enable_dropout_only(model)
    else:
        model.train()

    all_mean = []
    all_scale2 = []   # E[diag(Sigma)]
    all_var_epi = []  # Var[mu]

    df_use = float(getattr(model, "student_df", df))
    t_var_factor = df_use / (df_use - 2.0) if df_use > 2.0 else float("inf")

    for batch in loader:
        if len(batch) == 4:
            X, y, y_bl, meta = batch
        elif len(batch) == 3:
            X, y, meta = batch
        else:
            raise ValueError(f"mc_predict_loader: unexpected batch size {len(batch)}")

        X = X.to(device, non_blocking=(device.type == "cuda"))

        mu_samples = []
        scale2_samples = []

        for _ in range(int(T)):
            try:
                out = model(X, return_kl=True)
            except TypeError:
                out = model(X)

            if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                raise RuntimeError(
                    "[mc_predict_loader] Expected model output like (mu, chol_params, d_rec, kl), "
                    f"but got type={type(out)} len={len(out) if isinstance(out, (tuple, list)) else 'NA'}"
                )

            pred, chol_params, d_rec, kl = out[:4]   # pred: (B,win,3), chol_params: (B,win,6)

            if pred.dim() != 3 or pred.size(-1) != 3:
                raise RuntimeError(f"[mc_predict_loader] pred must be (B,win,3), got {tuple(pred.shape)}")
            if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                raise RuntimeError(f"[mc_predict_loader] chol_params must be (B,win,6), got {tuple(chol_params.shape)}")

            # ---- 取中心时间点 ----
            t0 = int(pred.shape[1] // 2)

            pred_c = pred[:, t0, :]                 # (B,3)
            chol_c = chol_params[:, t0, :]          # (B,6)

            # build L for center point
            chol_c_seq = chol_c.unsqueeze(1)        # (B,1,6)
            L_c = build_scale_tril_3x3(chol_c_seq)  # (B,1,3,3)
            scale_c = scale_tril_to_scale_matrix(L_c)          # (B,1,3,3)
            var_diag_c = torch.diagonal(scale_c, dim1=-2, dim2=-1).squeeze(1)  # (B,3)

            mu_samples.append(pred_c.detach().cpu())
            scale2_samples.append(var_diag_c.detach().cpu())

        mu_stack = torch.stack(mu_samples, 0)          # (T,B,3)
        mean_b   = mu_stack.mean(0)                    # (B,3)
        var_epi  = mu_stack.var(0, unbiased=False)     # (B,3)

        scale2_stack = torch.stack(scale2_samples, 0)  # (T,B,3)
        mean_scale2  = scale2_stack.mean(0)            # (B,3)

        all_mean.append(mean_b)
        all_var_epi.append(var_epi)
        all_scale2.append(mean_scale2)

    if was_train:
        model.train()
    else:
        model.eval()

    mean_n = torch.cat(all_mean, 0)               # (N,3)
    var_epi_n = torch.cat(all_var_epi, 0)         # (N,3)
    mean_scale2_n = torch.cat(all_scale2, 0)      # (N,3)

    # Student-t aleatoric 方差：diag(Sigma) * df/(df-2)
    var_ale_t_n = mean_scale2_n * float(t_var_factor)

    # 总预测方差 = epistemic + aleatoric
    var_pred_n = var_epi_n + var_ale_t_n
    std_pred_n = torch.sqrt(torch.clamp(var_pred_n, min=0.0))

    if return_scale:
        scale_n = torch.sqrt(torch.clamp(mean_scale2_n, min=0.0))  # (N,3)
        return mean_n.numpy(), std_pred_n.numpy(), scale_n.numpy()

    return mean_n.numpy(), std_pred_n.numpy()


def plot_uncertainty_hist(std_flat, out_dir, tag="val", q_clip=99.0, logx=False,
                          draw_q_lines=False):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    std_flat = np.asarray(std_flat, dtype=np.float32).reshape(-1, 3)
    names = ["VP", "VS", "RHOB"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.2), constrained_layout=True)

    for i in range(3):
        ax = axes[i]
        x = std_flat[:, i]
        x = x[np.isfinite(x)]
        if x.size == 0:
            ax.set_title(f"Predictive σ — {names[i]} (empty)")
            continue

        # clip for display
        hi = np.percentile(x, float(q_clip))
        x_clip = np.clip(x, 0.0, hi)

        ax.hist(x_clip, bins=30, alpha=0.95)
        ax.set_title(f"Predictive σ — {names[i]}")
        ax.set_xlabel("σ (clipped)")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25)

        if logx:
            ax.set_xscale("log")

        # ✅ 竖线（p90/p95/p99）默认不画
        if draw_q_lines:
            p90 = np.percentile(x, 90)
            p95 = np.percentile(x, 95)
            p99 = np.percentile(x, 99)
            for p in [p90, p95, p99]:
                ax.axvline(p, linewidth=1.2, alpha=0.7)

    out_png = os.path.join(out_dir, f"uncertainty_hist_{tag}.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print("[SAVE]", out_png)



def plot_global_means_tripanel(y_true, y_pred_mu, y_pred_std, out_dir, tag="val"):
    labs = ["VP (m/s)", "VS (m/s)", "RHOB (g/cc)"]
    yt = y_true.mean(axis=0)
    yp = y_pred_mu.mean(axis=0)
    ys = y_pred_std.mean(axis=0)

    import matplotlib.pyplot as plt, os
    plt.figure(figsize=(12,4))
    for i, lab in enumerate(labs):
        ax = plt.subplot(1,3,i+1)
        ax.bar([0], [yt[i]], width=0.35, label="True")
        ax.bar([1], [yp[i]], width=0.35, label="Pred μ")
        ax.errorbar([1], [yp[i]], yerr=[ys[i]], fmt='o', capsize=4)
        ax.set_xticks([0,1]); ax.set_xticklabels(["True","Pred"])
        ax.set_title(lab); ax.grid(alpha=.3)
        re = abs(yp[i]-yt[i])/(abs(yt[i])+1e-8)*100
        ax.text(0.5, ax.get_ylim()[1]*0.95, f"{re:.2f}%", ha="center", va="top")
        if i==0: ax.legend(loc="upper left")
    plt.tight_layout()
    out = os.path.join(out_dir, f"global_means_tripanel_{tag}.png")
    plt.savefig(out, dpi=220, bbox_inches="tight"); plt.close()
    print("[SAVE]", out)

import torch

def _predict_mu_sd_compat(model, Xb, ds, device,
                          Tmc=30, temp_scale=None, df: float = 4.0,
                          mc_train_mode: bool = True,
                          mode: str = "pred"):
    """
    统一输出：MU, SD （物理单位）shape = (T_eff, 3)

    - 自动兼容 predict_distribution_t(...) 是否支持 dropout_only / mc_train_mode 等参数
    - 自动兼容输出结构：dict / tuple / list
    """
    import numpy as np
    import torch
    import inspect

    # ---- call predict_distribution_t with compat kwargs ----
    fn = getattr(model, "predict_distribution_t", None)
    if fn is None:
        raise AttributeError("model.predict_distribution_t not found")

    sig = None
    try:
        sig = inspect.signature(fn)
        params = set(sig.parameters.keys())
    except Exception:
        params = set()  # signature 拿不到就走 try/except 兜底

    kwargs = {}
    # 常见参数：你代码里用过哪些就放哪些（存在才传）
    if "Tmc" in params:
        kwargs["Tmc"] = int(Tmc)
    if "temp_scale" in params:
        kwargs["temp_scale"] = temp_scale
    if "df" in params:
        kwargs["df"] = float(df)
    if "mc_train_mode" in params:
        kwargs["mc_train_mode"] = bool(mc_train_mode)
    if "mode" in params:
        kwargs["mode"] = str(mode)

    # ✅ 关键：dropout_only 只有在对方支持时才传
    # （你现在的 predict_distribution_t 不支持，所以不会传，自然不报错）
    if "dropout_only" in params:
        kwargs["dropout_only"] = True

    # ---- manage train/eval for MC dropout ----
    was_training = model.training
    if mc_train_mode:
        model.train()
    else:
        model.eval()

    out = None
    try:
        out = fn(Xb, **kwargs) if len(params) > 0 else fn(Xb)  # params 为空就别乱传
    except TypeError:
        # signature/params 判断失败时的兜底：逐步降级
        try:
            out = fn(Xb, Tmc=int(Tmc), temp_scale=temp_scale, df=float(df))
        except TypeError:
            out = fn(Xb)
    finally:
        model.train(was_training)

    # ---- parse output -> (mu, sd) in normalized or physical ----
    def _to_np(x):
        if torch.is_tensor(x):
            x = x.detach().float().cpu().numpy()
        return np.asarray(x)

    mu = sd = None

    if isinstance(out, dict):
        for k in ["mu", "mean", "pred_mu", "m"]:
            if k in out:
                mu = out[k]; break
        for k in ["sd", "std", "sigma", "pred_sd", "s"]:
            if k in out:
                sd = out[k]; break

        # 有些会给 var
        if sd is None:
            for k in ["var", "variance", "pred_var"]:
                if k in out:
                    v = out[k]
                    sd = torch.sqrt(v) if torch.is_tensor(v) else np.sqrt(_to_np(v))
                    break

    elif isinstance(out, (tuple, list)):
        # 常见 (mu, sd) / (mu, var) / (mu, sd, extra...)
        if len(out) >= 2:
            mu, sd = out[0], out[1]

            # 如果 sd 看起来像 var（全非负且量级很大），可按需改；这里不强判，保守只处理明显 var 的情况
            # 你也可以删掉下面这段
            try:
                sd_np = _to_np(sd)
                if (sd_np >= 0).all() and np.nanmax(sd_np) > 1e3 and np.nanmax(sd_np) > 10 * np.nanmax(_to_np(mu)**2 + 1e-12):
                    sd = np.sqrt(sd_np)
            except Exception:
                pass
        else:
            raise ValueError(f"predict_distribution_t returned list/tuple of len={len(out)}; cannot parse")

    else:
        raise ValueError(f"Unexpected predict_distribution_t output type: {type(out)}")

    if mu is None or sd is None:
        raise ValueError(f"Cannot parse (mu, sd) from predict_distribution_t output: {type(out)}")

    mu = _to_np(mu)
    sd = _to_np(sd)

    # ---- ensure shape (T,3) ----
    mu = mu.reshape(mu.shape[0], -1)
    sd = sd.reshape(sd.shape[0], -1)
    if mu.shape[1] != 3:
        # 兜底：如果多维，取前3
        mu = mu[:, :3]
        sd = sd[:, :3]

    # ---- denormalize to physical ----
    # 你的 ds.denormalize_y 支持 torch / numpy，这里用 torch 更稳
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)

    mu_phys = ds.denormalize_y(mu_t).detach().cpu().numpy()
    # SD 的反归一：乘以 Y_std（不加均值）
    Ys = torch.as_tensor(ds.Y_std, dtype=sd_t.dtype, device=sd_t.device).view(1, 3)
    sd_phys = (sd_t * Ys).detach().cpu().numpy()

    return mu_phys.astype(np.float32), sd_phys.astype(np.float32)


@torch.no_grad()
def plot_profile_at(model, ds, device, l, t, out_dir,
                    tag="profile", Tmc=30, temp_scale=None,
                    space="depth",
                    fdom: float = 45.0, dt: float = 0.001, df: float = 4.0):
    import os, numpy as np, torch, matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    def _r2_1d(y_true, y_pred, eps=1e-12):
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        n = min(y_true.size, y_pred.size)
        if n <= 1:
            return np.nan
        y_true = y_true[:n]
        y_pred = y_pred[:n]
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot < eps:
            return np.nan
        return 1.0 - ss_res / ss_tot

    df_use = float(getattr(model, "student_df", df))

    # ---------------- main ----------------
    L, Tn, A_all, _ = ds.stack.shape
    assert 0 <= l < L and 0 <= t < Tn, "plot_profile_at: 井位越界"
    h = ds.win // 2

    line_ctx = int(getattr(ds, "line_ctx", 1))
    line_ctx = max(1, line_ctx)
    r = line_ctx // 2

    tau_stride = int(getattr(ds, "time_stride", 1))
    tau_stride = max(1, tau_stride)

    # True
    Y_mod = ds.mod[l, t, ds.props_idx, :].astype(np.float32)
    if Y_mod.ndim == 2 and Y_mod.shape[0] == 3:
        Y_mod = Y_mod.T
    N_mod = Y_mod.shape[0]
    if N_mod <= 2 * h + 1:
        print(f"[plot_profile_at] N_mod too small (N={N_mod}, win={ds.win}) at (l={l}, t={t}), skip.")
        return

    tau_list = list(range(h, N_mod - h, tau_stride))
    if len(tau_list) == 0:
        print(f"[plot_profile_at] no window for (l={l}, t={t}), skip.")
        return

    # lines context indices
    l0 = max(0, l - r)
    l1 = min(L - 1, l + r)
    ls = list(range(l0, l1 + 1))
    while len(ls) < line_ctx:
        if ls[0] > 0:
            ls = [ls[0] - 1] + ls
        elif ls[-1] < L - 1:
            ls = ls + [ls[-1] + 1]
        else:
            ls = [ls[0]] * line_ctx
            break
    if len(ls) > line_ctx:
        mid = len(ls) // 2
        half = line_ctx // 2
        ls = ls[mid - half: mid - half + line_ctx]
    ls_idx = np.asarray(ls, dtype=np.int64)

    # angles_idx
    ang = getattr(ds, "angles_idx", None)
    if ang is None:
        ang_idx = np.arange(A_all, dtype=np.int64)
    elif isinstance(ang, slice):
        ang_idx = np.arange(A_all, dtype=np.int64)[ang]
    else:
        ang_idx = np.asarray(ang, dtype=np.int64).reshape(-1)

    # ---------------- normalization stats ----------------
    X_mean = np.asarray(ds.X_mean, dtype=np.float32)
    X_std = np.asarray(ds.X_std, dtype=np.float32)

    use_angle_time = (X_mean.ndim == 2)

    # Always share the training patch generator and normalization to prevent
    # plotted PW3 profiles from missing a seismic/time-position feature.
    X_list = []
    for tau in tau_list:
        Xpatch = ds._get_x_patch_25d(int(l), int(t), int(tau))
        if ds.X_mean.ndim == 2:
            Xn = (Xpatch - ds.X_mean[:, None, :]) / ds.X_std[:, None, :]
        else:
            Xn = (Xpatch - ds.X_mean[:, None, None]) / ds.X_std[:, None, None]
        X_list.append(torch.from_numpy(Xn.astype(np.float32)).float())
    Xb = torch.stack(X_list, 0).to(device)

    # ---------------- MC prediction ----------------
    was_training = bool(model.training)
    model.train()
    try:
        mu_samples = []
        scale_samples = []

        for _ in range(int(Tmc)):
            out = model(Xb, return_kl=True)
            if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                raise RuntimeError(
                    "[plot_profile_at] Expected model output like (mu_attr, chol_params, d_rec, kl), "
                    f"but got type={type(out)} len={len(out) if isinstance(out, (tuple, list)) else 'NA'}"
                )

            if len(out) >= 5:
                mu_attr, chol_params, d_rec, kl, extra = out[:5]
            else:
                mu_attr, chol_params, d_rec, kl = out[:4]

            if mu_attr.dim() != 3 or mu_attr.size(-1) != 3:
                raise RuntimeError(f"[plot_profile_at] mu_attr must be (B,win,3), got {tuple(mu_attr.shape)}")
            if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                raise RuntimeError(f"[plot_profile_at] chol_params must be (B,win,6), got {tuple(chol_params.shape)}")

            t0 = int(mu_attr.shape[1] // 2)

            mu_c = mu_attr[:, t0, :]
            chol_c = chol_params[:, t0, :].unsqueeze(1)
            L_c = build_scale_tril_3x3(chol_c)
            scale_c = scale_tril_to_scale_matrix(L_c)
            var_c = torch.diagonal(scale_c, dim1=-2, dim2=-1).squeeze(1)
            sd_c = torch.sqrt(torch.clamp(var_c, min=1e-12))

            mu_samples.append(mu_c.detach().cpu())
            scale_samples.append(sd_c.detach().cpu())

        mu_stack = torch.stack(mu_samples, 0)
        scale_stack = torch.stack(scale_samples, 0)

        mu_mean_n = mu_stack.mean(0)
        var_epi_n = mu_stack.var(0, unbiased=False)

        t_var_factor = (df_use / (df_use - 2.0)) if df_use > 2.0 else 1.0
        mean_var_ale_n = (scale_stack ** 2).mean(0) * t_var_factor
        std_n = torch.sqrt(torch.clamp(var_epi_n + mean_var_ale_n, min=1e-12))

        Y_mean_t = torch.as_tensor(ds.Y_mean, dtype=mu_mean_n.dtype, device=mu_mean_n.device).view(1, 3)
        Y_std_t = torch.as_tensor(ds.Y_std, dtype=mu_mean_n.dtype, device=mu_mean_n.device).view(1, 3)

        MU = (mu_mean_n * Y_std_t + Y_mean_t).cpu().numpy()
        SD = (std_n * Y_std_t).cpu().numpy()

    finally:
        model.train(was_training) if was_training else model.eval()

    # ---------------- align ----------------
    y_true_eff = Y_mod[np.asarray(tau_list, dtype=np.int64), :]
    n = min(len(tau_list), y_true_eff.shape[0], MU.shape[0], SD.shape[0])
    if n <= 1:
        print(f"[plot_profile_at] effective length too small at (l={l}, t={t}), skip.")
        return

    y_axis_mod = np.arange(N_mod)
    y_axis_pred = np.asarray(tau_list[:n], dtype=np.int64)
    y_true_eff = y_true_eff[:n]
    MU = MU[:n]
    SD = SD[:n]

    # 仍然算 R²，但不显示在图上
    r2_list = [_r2_1d(y_true_eff[:, i], MU[:, i]) for i in range(3)]
    r2_mean = np.nanmean(r2_list) if np.isfinite(np.nanmean(r2_list)) else np.nan

    labs = [
        r"$V_p$",
        r"$V_s$",
        r"$\rho$"
    ]

    # ================== 这里开始是你要的新版排版 ==================
    fig, axes = plt.subplots(
        1, 3,
        figsize=(7.2, 12.0),   # 更窄，更像你第二张图
        sharey=True
    )

    # 只显示 18~100
    y_min_show, y_max_show = 18, 100

    for i, ax in enumerate(axes):
        ax.plot(Y_mod[:, i], y_axis_mod, color="k", lw=1.0, label="True")
        ax.plot(MU[:, i], y_axis_pred, color="r", lw=1.1, label="Pred μ")
        ax.fill_betweenx(
            y_axis_pred,
            MU[:, i] - SD[:, i],
            MU[:, i] + SD[:, i],
            color="0.8", alpha=0.45, linewidth=0,
            label="±1σ" if i == 0 else None
        )

        ax.grid(alpha=0.25)
        ax.set_ylim(y_max_show, y_min_show)   # 反转 + 限定 18~100
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

        # 去掉顶部标题
        ax.set_title("")

        # 去掉底部 xlabel
        ax.set_xlabel("")

        # 把 VP / VS / RHOB 放到底部
        ax.text(
            0.5, -0.035, labs[i],
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=11
        )

    axes[0].set_ylabel("Time (s)" if space == "time" else "Depth index (tau)", fontsize=10)


    # 图例放右上角，和你原图接近
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper right", frameon=True, fontsize=9)

    # 更像第二张图的紧凑排版
    plt.subplots_adjust(left=0.08, right=0.94, top=0.93, bottom=0.09, wspace=0.10)

    fn = os.path.join(out_dir, f"{tag}_l{l}_t{t}_clean.png")
    plt.savefig(fn, dpi=220, bbox_inches="tight")
    plt.close()
    print("[SAVE]", fn)



# ===== Metrics: R2 / RMSE（按通道+总体统计，另存 CSV） =====
def compute_metrics_and_save(y_true_d, y_pred_d, out_dir, tag="val"):
    """
    y_true_d / y_pred_d: 物理空间 (N,3)
    产物：
      - metrics_{tag}.json
      - metrics_{tag}.csv
      - 控制台摘要

    新增：
      - per-channel: MAE, Corr
      - overall: MAE, Corr
      - top-level: mean_mae, std_mae, mean_corr, std_corr
      - 兼容数组风格导出: mae_d / rmse_d / r2_d / corr_d
    """
    import json, os, csv
    import numpy as np
    from sklearn.metrics import r2_score

    os.makedirs(out_dir, exist_ok=True)
    labs = ["VP", "VS", "RHOB"]

    y_true_d = np.asarray(y_true_d, dtype=np.float64)
    y_pred_d = np.asarray(y_pred_d, dtype=np.float64)

    def _mae(a, b):
        return float(np.mean(np.abs(a - b)))

    def _rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def _corr(a, b):
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        b = np.asarray(b, dtype=np.float64).reshape(-1)
        if a.size < 2 or b.size < 2:
            return float("nan")
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    # -------------------------
    # per-channel
    # -------------------------
    r2s, rmses, maes, corrs = [], [], [], []
    for i in range(3):
        yt = y_true_d[:, i]
        yp = y_pred_d[:, i]

        r2s.append(float(r2_score(yt, yp)))
        rmses.append(_rmse(yt, yp))
        maes.append(_mae(yt, yp))
        corrs.append(_corr(yt, yp))

    # -------------------------
    # overall（把三通道拼一起）
    # -------------------------
    yt_all = y_true_d.reshape(-1)
    yp_all = y_pred_d.reshape(-1)

    r2_overall = float(r2_score(yt_all, yp_all))
    rmse_overall = _rmse(yt_all, yp_all)
    mae_overall = _mae(yt_all, yp_all)
    corr_overall = _corr(yt_all, yp_all)

    # -------------------------
    # JSON
    # -------------------------
    js = {
        "per_channel": {
            labs[i]: {
                "R2": float(r2s[i]),
                "RMSE": float(rmses[i]),
                "MAE": float(maes[i]),
                "Corr": float(corrs[i]) if np.isfinite(corrs[i]) else None,
            }
            for i in range(3)
        },
        "overall": {
            "R2": float(r2_overall),
            "RMSE": float(rmse_overall),
            "MAE": float(mae_overall),
            "Corr": float(corr_overall) if np.isfinite(corr_overall) else None,
        },

        # 便于你后面论文表直接取
        "mean_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
        "mean_mae": float(np.mean(maes)),
        "std_mae": float(np.std(maes)),
        "mean_corr": float(np.nanmean(corrs)),
        "std_corr": float(np.nanstd(corrs)),

        # 兼容你 baseline 那种数组风格
        "mae_d": [float(x) for x in maes],
        "rmse_d": [float(x) for x in rmses],
        "r2_d": [float(x) for x in r2s],
        "corr_d": [float(x) if np.isfinite(x) else None for x in corrs],
    }

    with open(os.path.join(out_dir, f"metrics_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=2)

    # -------------------------
    # CSV
    # -------------------------
    with open(os.path.join(out_dir, f"metrics_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Channel", "R2", "RMSE", "MAE", "Corr"])
        for i in range(3):
            w.writerow([
                labs[i],
                f"{r2s[i]:.4f}",
                f"{rmses[i]:.4f}",
                f"{maes[i]:.4f}",
                f"{corrs[i]:.4f}" if np.isfinite(corrs[i]) else "nan",
            ])

        w.writerow([
            "Overall",
            f"{r2_overall:.4f}",
            f"{rmse_overall:.4f}",
            f"{mae_overall:.4f}",
            f"{corr_overall:.4f}" if np.isfinite(corr_overall) else "nan",
        ])
        w.writerow(["Mean RMSE", "", f"{np.mean(rmses):.4f}", "", ""])
        w.writerow(["Std RMSE", "", f"{np.std(rmses):.4f}", "", ""])
        w.writerow(["Mean MAE", "", "", f"{np.mean(maes):.4f}", ""])
        w.writerow(["Std MAE", "", "", f"{np.std(maes):.4f}", ""])
        w.writerow(["Mean Corr", "", "", "", f"{np.nanmean(corrs):.4f}"])
        w.writerow(["Std Corr", "", "", "", f"{np.nanstd(corrs):.4f}"])

    print(
        f"[METRICS/{tag}] "
        f"R² per-channel={['%.3f' % v for v in r2s]} overall={r2_overall:.3f} | "
        f"RMSE per-channel={['%.4f' % v for v in rmses]} overall={rmse_overall:.4f} | "
        f"MAE per-channel={['%.4f' % v for v in maes]} overall={mae_overall:.4f} | "
        f"Corr per-channel={[('%.3f' % v) if np.isfinite(v) else 'nan' for v in corrs]} "
        f"overall={corr_overall:.3f}"
    )


def expected_calibration_error_credible_dual(
    y_true_d, mu_d,
    std_pred_d,   # 预测分布总 std（epi + ale_t），物理单位
    scale_d,      # Student-t 的 scale σ，物理单位（与你训练 student_t_nll 一致）
    conf_levels=(0.5, 0.68, 0.8, 0.9, 0.95),
    df: float = 4.0
):
    """
    同时计算两套 ECE（per-channel）：
      1) Gaussian 口径：mu ± z * std_pred
      2) Student-t 口径：mu ± q_t(df) * scale

    返回：
      {
        "gaussian": [ece_vp, ece_vs, ece_rhob],
        "student_t": [...],
      }
    """
    import numpy as np
    from scipy.stats import norm
    from scipy.stats import t as student_t

    y_true_d  = np.asarray(y_true_d, dtype=np.float64)
    mu_d      = np.asarray(mu_d, dtype=np.float64)
    std_pred_d = np.asarray(std_pred_d, dtype=np.float64)
    scale_d    = np.asarray(scale_d, dtype=np.float64)

    ece_g = []
    ece_t = []

    for i in range(3):
        errs_g = []
        errs_t = []
        for a in conf_levels:
            # Gaussian
            z = norm.ppf((1.0 + a) / 2.0)
            lo_g = mu_d[:, i] - z * std_pred_d[:, i]
            hi_g = mu_d[:, i] + z * std_pred_d[:, i]
            emp_g = ((y_true_d[:, i] >= lo_g) & (y_true_d[:, i] <= hi_g)).mean()
            errs_g.append(abs(emp_g - a))

            # Student-t
            q = student_t.ppf((1.0 + a) / 2.0, df)
            lo_t = mu_d[:, i] - q * scale_d[:, i]
            hi_t = mu_d[:, i] + q * scale_d[:, i]
            emp_t = ((y_true_d[:, i] >= lo_t) & (y_true_d[:, i] <= hi_t)).mean()
            errs_t.append(abs(emp_t - a))

        ece_g.append(float(np.mean(errs_g)))
        ece_t.append(float(np.mean(errs_t)))

    return {"gaussian": ece_g, "student_t": ece_t}




def plot_well_posterior(depth, true_props, mean_props, std_props, out_png):
    """
    true_props, mean_props, std_props: (T, 3)  对应 VP/VS/RHOB
    depth: (T,)  深度或时间
    """
    import matplotlib.pyplot as plt
    names = ["VP", "VS", "RHOB"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 8), sharey=True)

    for i, ax in enumerate(axes):
        t  = true_props[:, i]
        mu = mean_props[:, i]
        sd = std_props[:, i]

        ax.plot(t,  depth, "k",  lw=1.0, label="True")
        ax.plot(mu, depth, "gold", lw=1.4, label="Pred μ")
        ax.fill_betweenx(
            depth,
            mu - sd, mu + sd,
            alpha=0.25, label="±1σ"
        )
        ax.invert_yaxis()
        ax.set_title(names[i])
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.set_ylabel("Time / Depth")

    axes[0].legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _ricker(length=101, dt=0.001, fdom=45.0):
    import numpy as np
    t = np.arange(length)*dt - (length*dt)/2
    w = (1 - 2*(np.pi*fdom*t)**2) * np.exp(-(np.pi*fdom*t)**2)
    return w.astype(np.float32)
@torch.no_grad()
def predict_distribution_t(model, Xb, ds, device, Tmc: int = 30, temp_scale=None, df: float = 4.0):
    """
    Xb: torch Tensor (支持 2.5D: [B,A,line_ctx,win] 或 1D: [B,in_dim])
    return:
      MU_phys, SD_phys   (物理单位, SD 是 t predictive std 的 epi+ale 合成)
    """

    df_use = float(getattr(model, "student_df", df))
    was_training = model.training
    model.train()  # 采样模式

    mus = []
    ales = []

    for _ in range(int(Tmc)):
        try:
            out = model(Xb, return_kl=False)
        except TypeError:
            out = model(Xb)

        pred, logvar, _ = _unpack_forward(out, device)

        if (logvar is not None) and (temp_scale is not None):
            logvar = _apply_temp_to_logvar(logvar, temp_scale)

        mus.append(pred.detach().cpu())

        if logvar is not None:
            scale = torch.exp(0.5 * logvar.detach().cpu())  # t 的 scale
            std_t = scale * float((df_use / (df_use - 2.0)) ** 0.5)  # ✅ predictive std
            ales.append(std_t)

    model.train(was_training)

    mus_t = torch.stack(mus, 0)      # (Tmc, B, 3)
    mu_n  = mus_t.mean(0).numpy()
    epi_n = mus_t.std(0).numpy()

    if len(ales) > 0:
        ale_n = torch.stack(ales, 0).mean(0).numpy()
        std_n = np.sqrt(epi_n**2 + ale_n**2)
    else:
        std_n = epi_n

    Y_mean = np.asarray(ds.Y_mean, dtype=np.float32).reshape(1, -1)
    Y_std  = np.asarray(ds.Y_std,  dtype=np.float32).reshape(1, -1)

    MU_phys = mu_n * Y_std + Y_mean
    SD_phys = std_n * Y_std
    return MU_phys, SD_phys


def _maybe_add_line_diff(Xb: torch.Tensor, ds) -> torch.Tensor:
    """
    若 ds.add_line_diff=True 且 Xb 是 [B, A, line_ctx, win]，则拼成 [B, 2A, line_ctx, win]:
      Xd = X - X_center
      cat([X, Xd], dim=1)
    """
    import torch
    if (not torch.is_tensor(Xb)) or Xb.dim() != 4:
        return Xb
    if not bool(getattr(ds, "add_line_diff", False)):
        return Xb

    A = int(len(getattr(ds, "angles_idx", []))) if getattr(ds, "angles_idx", None) is not None else int(Xb.size(1))
    # A 的更稳取法：以当前 Xb 的通道数作为 raw A
    A = int(Xb.size(1))

    # 已经是 2A 就不动
    if Xb.size(1) == 2 * A:
        return Xb

    hl = Xb.size(2) // 2
    Xc = Xb[:, :, hl, :].unsqueeze(2)    # [B, A, 1, win]
    Xd = Xb - Xc                         # [B, A, line_ctx, win]
    return torch.cat([Xb, Xd], dim=1)    # [B, 2A, line_ctx, win]

@torch.no_grad()
def plot_well_physical_with_bandlimit(model, ds, device, l, t, out_dir,
                                      Tmc=30, fdom=45.0, dt=0.001,
                                      tag="well_phys", temp_scale=None,
                                      df: float = 4.0,
                                      bl_mode: str = "ricker",     # "ricker" / "soft_bandpass"
                                      bl_taper: float = 0.25,
                                      bl_bw_frac: float = 0.90):
    """
    2.5D 纵剖：True / Band-limited True / Pred μ ±1σ（物理单位）

    当前版本：
      - 不依赖 predict_distribution_t
      - 直接使用当前模型输出 (mu_attr, chol_params, d_rec, kl)
      - 取中心时间点 t0 = win//2
      - σ 来自联合协方差对角线
    """


    os.makedirs(out_dir, exist_ok=True)
    df_use = float(getattr(model, "student_df", df))
    # ==========================================================
    # 1) 真值
    # ==========================================================
    Y_mod = ds.mod[l, t, ds.props_idx, :].astype(np.float32)   # (3,N) or (N,3)
    if Y_mod.ndim == 2 and Y_mod.shape[0] == 3:
        Y_mod = Y_mod.T
    if not (Y_mod.ndim == 2 and Y_mod.shape[1] == 3):
        raise ValueError(f"[plot_well_physical_with_bandlimit] Unexpected Mod shape: {Y_mod.shape}")

    N_mod = int(Y_mod.shape[0])
    win = int(ds.win)
    h = win // 2

    if N_mod <= 2 * h + 1:
        print(f"[WARN] N_mod too small (N={N_mod}, win={win}) at (l={l}, t={t})")
        return

    tau_stride = int(getattr(ds, "time_stride", 1))
    tau_stride = max(1, tau_stride)
    tau_list = list(range(h, N_mod - h, tau_stride))
    if len(tau_list) == 0:
        print(f"[WARN] no valid tau_list at (l={l}, t={t})")
        return

    # ==========================================================
    # 2) 带限真值
    # ==========================================================
    def _ricker_vec(L=101, dt=0.001, fdom=45.0):
        tt = (np.arange(L, dtype=np.float32) - L // 2) * dt
        x = np.pi * fdom * tt
        w = (1.0 - 2.0 * x ** 2) * np.exp(-x ** 2)
        w = w / (np.sqrt(np.sum(w * w)) + 1e-12)
        return w.astype(np.float32)

    def _fft_soft_bandpass_1d(y: np.ndarray, dt: float, f_low: float, f_high: float, taper: float = 0.25):
        y = np.asarray(y, dtype=np.float32)
        n = y.size
        if n < 4:
            return y.copy()
        m = float(y.mean())
        x = y - m

        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, d=dt)

        bw = max(1e-6, float(f_high - f_low))
        tw = float(taper) * bw

        w = np.zeros_like(f, dtype=np.float32)

        core = (f >= (f_low + tw)) & (f <= (f_high - tw))
        w[core] = 1.0

        left = (f >= f_low) & (f < (f_low + tw))
        if np.any(left):
            u = (f[left] - f_low) / max(tw, 1e-6)
            w[left] = 0.5 - 0.5 * np.cos(np.pi * u)

        right = (f > (f_high - tw)) & (f <= f_high)
        if np.any(right):
            u = (f_high - f[right]) / max(tw, 1e-6)
            w[right] = 0.5 - 0.5 * np.cos(np.pi * u)

        xr = np.fft.irfft(X * w, n=n).astype(np.float32)
        return xr + m

    def _bandlimit_true_full(y: np.ndarray, dt: float, fdom: float, mode: str):
        y = np.asarray(y, dtype=np.float32)
        mode = str(mode).lower()

        if mode == "soft_bandpass":
            nyq = 0.5 / float(dt)
            bw = max(1e-6, float(bl_bw_frac) * float(fdom))
            f_low = max(0.0, float(fdom) - 0.5 * bw)
            f_high = min(nyq * 0.999, float(fdom) + 0.5 * bw)
            return _fft_soft_bandpass_1d(y, dt=dt, f_low=f_low, f_high=f_high, taper=float(bl_taper))

        w = _ricker_vec(L=101, dt=dt, fdom=fdom)
        m = float(y.mean())
        x = y - m

        pad = len(w) // 2
        xpad = np.pad(x, (pad, pad), mode="reflect") if pad > 0 else x
        ypad = np.convolve(xpad, w, mode="same").astype(np.float32)
        y_bl = ypad[pad:-pad] if pad > 0 else ypad
        return y_bl + m

    Y_bl = np.empty_like(Y_mod)
    for i in range(3):
        Y_bl[:, i] = _bandlimit_true_full(Y_mod[:, i], dt=float(dt), fdom=float(fdom), mode=bl_mode)

    depth_axis = np.asarray(tau_list, dtype=np.int64)
    Yc = Y_mod[depth_axis, :]
    Y_blc = Y_bl[depth_axis, :]

    # ==========================================================
    # 3) 构造 2.5D 输入
    # ==========================================================
    tmp = _build_windows_25d(
        ds, l, t,
        tau_list=tau_list,
        line_ctx=int(getattr(ds, "line_ctx", 1))
    )
    Xb = tmp[0].to(device)

    # 与训练一致：add_line_diff
    # _build_windows_25d already provides all 7 trained channels; do not concatenate again.

    # ==========================================================
    # 4) MC 预测（中心点兼容）
    # ==========================================================
    was_training = bool(model.training)
    model.train()   # 允许 dropout / BNN 随机性

    mu_samples = []
    scale_samples = []

    try:
        for _ in range(int(Tmc)):
            try:
                out = model(Xb, return_kl=True)
            except TypeError:
                out = model(Xb)

            if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                raise RuntimeError(
                    "[plot_well_physical_with_bandlimit] Expected model output like "
                    "(mu_attr, chol_params, d_rec, kl)"
                )

            extra = None
            if isinstance(out, (tuple, list)):
                if len(out) >= 5:
                    mu_attr, chol_params, d_rec, kl, extra = out[:5]
                elif len(out) >= 4:
                    mu_attr, chol_params, d_rec, kl = out[:4]
                else:
                    raise RuntimeError(f"Unexpected model output len={len(out)}")
            else:
                raise RuntimeError("Model output must be tuple/list")

            if mu_attr.dim() != 3 or mu_attr.size(-1) != 3:
                raise RuntimeError(
                    f"[plot_well_physical_with_bandlimit] mu_attr bad shape={tuple(mu_attr.shape)}"
                )
            if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                raise RuntimeError(
                    f"[plot_well_physical_with_bandlimit] chol_params bad shape={tuple(chol_params.shape)}"
                )

            t0 = int(mu_attr.shape[1] // 2)

            mu_c_n = mu_attr[:, t0, :]                   # [B,3]
            chol_c = chol_params[:, t0, :].unsqueeze(1)  # [B,1,6]

            L_c = build_scale_tril_3x3(chol_c)           # [B,1,3,3]
            scale_c = scale_tril_to_scale_matrix(L_c)               # [B,1,3,3]
            var_c_n = torch.diagonal(scale_c, dim1=-2, dim2=-1).squeeze(1)  # [B,3]
            sd_c_n = torch.sqrt(torch.clamp(var_c_n, min=1e-12))

            mu_samples.append(mu_c_n.detach().cpu())
            scale_samples.append(sd_c_n.detach().cpu())

    finally:
        model.train(was_training) if was_training else model.eval()

    mu_stack = torch.stack(mu_samples, dim=0)         # [Tmc,B,3]
    scale_stack = torch.stack(scale_samples, dim=0)   # [Tmc,B,3]

    mu_mean_n = mu_stack.mean(dim=0)                  # [B,3]
    var_epi_n = mu_stack.var(dim=0, unbiased=False)   # [B,3]

    t_var_factor = df_use / (df_use - 2.0) if float(df) > 2.0 else 1.0
    mean_var_ale_n = (scale_stack ** 2).mean(dim=0) * t_var_factor
    std_n = torch.sqrt(torch.clamp(var_epi_n + mean_var_ale_n, min=1e-12))   # [B,3]

    # ==========================================================
    # 5) 反归一化到物理空间
    # ==========================================================
    Y_mean_t = torch.as_tensor(ds.Y_mean, device=mu_mean_n.device, dtype=mu_mean_n.dtype).view(1, 3)
    Y_std_t = torch.as_tensor(ds.Y_std, device=mu_mean_n.device, dtype=mu_mean_n.dtype).view(1, 3)

    MU = (mu_mean_n * Y_std_t + Y_mean_t).cpu().numpy()    # [B,3]
    SD = (std_n * Y_std_t).cpu().numpy()                   # [B,3]

    # ==========================================================
    # 6) 对齐
    # ==========================================================
    n = min(MU.shape[0], SD.shape[0], Yc.shape[0], Y_blc.shape[0], depth_axis.shape[0])
    MU, SD = MU[:n], SD[:n]
    Yc, Y_blc = Yc[:n], Y_blc[:n]
    depth_axis = depth_axis[:n]

    # ==========================================================
    # 7) 画图
    # ==========================================================
    labs = ["VP", "VS", "RHOB"]
    plt.figure(figsize=(12, 8))

    for i in range(3):
        ax = plt.subplot(3, 1, i + 1)
        ax.plot(Yc[:, i], depth_axis, color="k", lw=1.2, label="True")
        ax.plot(Y_blc[:, i], depth_axis, color="g", lw=1.0, ls="--", label=f"BL True ({bl_mode})")
        ax.plot(MU[:, i], depth_axis, color="b", lw=1.4, label="Pred μ")
        ax.fill_betweenx(
            depth_axis,
            MU[:, i] - SD[:, i],
            MU[:, i] + SD[:, i],
            color="b", alpha=0.25, label="±1σ" if i == 0 else None
        )
        ax.set_ylabel(labs[i])
        ax.grid(alpha=.3)
        ax.invert_yaxis()

        if i == 0:
            ax.set_title(
                f"Well (l={l}, t={t}) — win={win}, line_ctx={getattr(ds,'line_ctx',1)}, "
                f"stride={tau_stride}, df={df}"
            )
            ax.legend(loc="upper right")

    plt.gca().set_xlabel("Property value (physical units)")
    fn = os.path.join(out_dir, f"{tag}_l{l}_t{t}.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=220, bbox_inches="tight")
    plt.close()
    print("[SAVE]", fn)

def plot_profile_01(model, ds, device, l, t, out_dir,
                    Tmc=30, tag="profile_01", temp_scale=None,
                    df: float = 4.0):
    """
    2.5D 版：画一张“全部归一到 0~1”的纵剖面
    - 曲线：True、Pred μ、±1σ
    - 每通道 R²（在物理单位、有效点上计算）
    当前版本：
      - 不再依赖旧的 predict_distribution_t
      - 直接使用当前模型输出 (mu_attr, chol_params, d_rec, kl)
      - 取中心时间点 t0 = win//2
    """
    import os, numpy as np, matplotlib.pyplot as plt, torch
    os.makedirs(out_dir, exist_ok=True)
    df_use = float(getattr(model, "student_df", df))
    def _r2_1d(y_true, y_pred, eps=1e-12):
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        n = min(y_true.size, y_pred.size)
        if n <= 1:
            return np.nan
        y_true = y_true[:n]
        y_pred = y_pred[:n]
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot < eps:
            return np.nan
        return 1.0 - ss_res / ss_tot

    t_var_factor = (df_use / (df_use - 2.0)) if df_use > 2.0 else 1.0
    # ---------- 真值 ----------
    Y_mod = ds.mod[l, t, ds.props_idx, :].astype(np.float32)
    if Y_mod.ndim == 2 and Y_mod.shape[0] == 3:
        Y_mod = Y_mod.T
    N_mod = int(Y_mod.shape[0])

    win = int(ds.win)
    h = win // 2
    if N_mod <= 2 * h + 1:
        print(f"[WARN] plot_profile_01: N_mod too small (N={N_mod}, win={win}) at (l={l}, t={t})")
        return

    tau_stride = int(getattr(ds, "time_stride", 1))
    tau_stride = max(1, tau_stride)
    tau_list = list(range(h, N_mod - h, tau_stride))
    if len(tau_list) == 0:
        print(f"[WARN] plot_profile_01: no valid tau_list at (l={l}, t={t})")
        return

    tau_axis = np.asarray(tau_list, dtype=np.int64)
    Yc_phys = Y_mod[tau_axis, :]

    # ---------- 2.5D 输入 ----------
    tmp = _build_windows_25d(ds, l, t, tau_list=tau_list, line_ctx=int(getattr(ds, "line_ctx", 1)))
    Xb = tmp[0].to(device)

    # _build_windows_25d already provides all 7 trained channels; do not concatenate again.

    # ---------- MC prediction: center-point compatible ----------
    was_training = bool(model.training)
    model.train()
    try:
        mu_samples = []
        scale_samples = []

        for _ in range(int(Tmc)):
            out = model(Xb, return_kl=True)
            if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                raise RuntimeError(
                    "[plot_profile_01] Expected model output like (mu_attr, chol_params, d_rec, kl)"
                )

            extra = None
            if isinstance(out, (tuple, list)):
                if len(out) >= 5:
                    mu_attr, chol_params, d_rec, kl, extra = out[:5]
                elif len(out) >= 4:
                    mu_attr, chol_params, d_rec, kl = out[:4]
                else:
                    raise RuntimeError(f"Unexpected model output len={len(out)}")
            else:
                raise RuntimeError("Model output must be tuple/list")

            if mu_attr.dim() != 3 or mu_attr.size(-1) != 3:
                raise RuntimeError(f"[plot_profile_01] mu_attr bad shape={tuple(mu_attr.shape)}")
            if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                raise RuntimeError(f"[plot_profile_01] chol_params bad shape={tuple(chol_params.shape)}")

            t0 = int(mu_attr.shape[1] // 2)

            mu_c = mu_attr[:, t0, :]                        # [T_eff,3]
            chol_c = chol_params[:, t0, :].unsqueeze(1)     # [T_eff,1,6]

            L_c = build_scale_tril_3x3(chol_c)              # [T_eff,1,3,3]
            scale_c = scale_tril_to_scale_matrix(L_c)                  # [T_eff,1,3,3]
            var_c = torch.diagonal(scale_c, dim1=-2, dim2=-1).squeeze(1)  # [T_eff,3]
            sd_c = torch.sqrt(torch.clamp(var_c, min=1e-12))

            mu_samples.append(mu_c.detach().cpu())
            scale_samples.append(sd_c.detach().cpu())

        mu_stack = torch.stack(mu_samples, 0)            # [Tmc,T_eff,3]  normalized
        scale_stack = torch.stack(scale_samples, 0)      # [Tmc,T_eff,3]  normalized

        mu_mean_n = mu_stack.mean(0)                     # [T_eff,3]
        var_epi_n = mu_stack.var(0, unbiased=False)      # [T_eff,3]

        t_var_factor = (df_use / (df_use - 2.0)) if df_use > 2.0 else 1.0
        mean_var_ale_n = (scale_stack ** 2).mean(0) * t_var_factor
        std_n = torch.sqrt(torch.clamp(var_epi_n + mean_var_ale_n, min=1e-12))   # [T_eff,3]

        # ✅ 反归一化到物理空间
        Y_mean_t = torch.as_tensor(ds.Y_mean, dtype=mu_mean_n.dtype, device=mu_mean_n.device).view(1, 3)
        Y_std_t = torch.as_tensor(ds.Y_std, dtype=mu_mean_n.dtype, device=mu_mean_n.device).view(1, 3)

        MU_phys = (mu_mean_n * Y_std_t + Y_mean_t).cpu().numpy()   # [T_eff,3]
        SD_phys = (std_n * Y_std_t).cpu().numpy()                  # [T_eff,3]

    finally:
        model.train(was_training) if was_training else model.eval()

    # ---------- 对齐 ----------
    n = min(Yc_phys.shape[0], MU_phys.shape[0], SD_phys.shape[0], tau_axis.shape[0])
    Yc_phys = Yc_phys[:n]
    MU_phys = MU_phys[:n]
    SD_phys = SD_phys[:n]
    tau_axis = tau_axis[:n]

    # ---------- R² ----------
    r2_list = [_r2_1d(Yc_phys[:, i], MU_phys[:, i]) for i in range(3)]
    r2_mean = np.nanmean(r2_list) if np.isfinite(np.nanmean(r2_list)) else np.nan

    # ---------- 0~1 归一化 ----------
    Y_norm = np.zeros_like(Yc_phys, dtype=np.float32)
    MU_norm = np.zeros_like(MU_phys, dtype=np.float32)
    SD_norm = np.zeros_like(SD_phys, dtype=np.float32)

    for i in range(3):
        lo = np.min([Yc_phys[:, i].min(), (MU_phys[:, i] - SD_phys[:, i]).min()])
        hi = np.max([Yc_phys[:, i].max(), (MU_phys[:, i] + SD_phys[:, i]).max()])
        span = float(hi - lo)
        if (not np.isfinite(span)) or span <= 1e-12:
            span = 1.0
        Y_norm[:, i] = (Yc_phys[:, i] - lo) / span
        MU_norm[:, i] = (MU_phys[:, i] - lo) / span
        SD_norm[:, i] = SD_phys[:, i] / span

    Y_norm = np.clip(Y_norm, -0.2, 1.2)
    MU_norm = np.clip(MU_norm, -0.2, 1.2)

    # ---------- 画图 ----------
    labs = [ r"$V_p$",r"$V_s$",r"$\rho$"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for i, name in enumerate(labs):
        ax = axes[i]
        ax.plot(tau_axis, Y_norm[:, i], lw=1.2, label="True")
        ax.plot(tau_axis, MU_norm[:, i], lw=1.4, label="Pred μ")
        ax.fill_between(
            tau_axis,
            MU_norm[:, i] - SD_norm[:, i],
            MU_norm[:, i] + SD_norm[:, i],
            alpha=0.25, label="±1σ" if i == 0 else None
        )

        r2_i = r2_list[i]
        txt = f"R²={r2_i:.3f}" if np.isfinite(r2_i) else "R²=nan"
        ax.set_title(f"{name} ({txt})")
        ax.set_ylabel(f"{name} (0→1)")
        ax.grid(alpha=.3)
        ax.text(
            0.98, 0.06, txt, transform=ax.transAxes,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.9)
        )
        if i == 0:
            ax.legend(loc="best")

    axes[-1].set_xlabel(f"Time index (tau)  (stride={tau_stride})")

    supt = (
        f"{tag}: line={l}, trace={t} | win={win}, line_ctx={getattr(ds,'line_ctx',1)}, "
        f"Tmc={Tmc}, df={df} | mean R²={'%.3f' % r2_mean if np.isfinite(r2_mean) else 'nan'}"
    )
    fig.suptitle(supt, y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fn = os.path.join(out_dir, f"{tag}_l{l}_t{t}.png")
    plt.savefig(fn, dpi=220, bbox_inches="tight")
    plt.close()
    print("[SAVE]", fn)


@torch.no_grad()
def fit_sigma_temperature(model, loader, device, ds, conf_levels=(0.5,0.68,0.8,0.9,0.95), T=30):
    """
    在验证集上拟合一个标量 τ，使得采用 σ' = τ·σ 的覆盖率更接近名义置信度。
    返回: tau(float)
    """
    from scipy.stats import norm
    was_training = model.training
    model.train()
    mus = []
    for _ in range(T):
        step = []
        for X, _, _ in loader:
            X = X.to(device)
            out = model(X, return_kl=False)
            mu = out[0] if isinstance(out, tuple) else out
            step.append(mu.detach().cpu())
        mus.append(torch.cat(step, 0))
    model.train(was_training)

    mu_n = torch.stack(mus,0).mean(0).numpy()
    epi  = torch.stack(mus,0).std(0).numpy()
    # 反归一化
    y_true = []
    for _, y, _ in loader: y_true.append(y)
    y_true = torch.cat(y_true,0).numpy() * ds.Y_std[None,:] + ds.Y_mean[None,:]
    mu_d   = mu_n * ds.Y_std[None,:] + ds.Y_mean[None,:]
    std_d  = epi  * ds.Y_std[None,:]

    # 用简单的一维 τ 最小化平方误差
    def coverage(tau):
        covs=[]
        for a in conf_levels:
            z = norm.ppf((1.0+a)/2.0)
            inside = ((y_true >= mu_d - z*(tau*std_d)) & (y_true <= mu_d + z*(tau*std_d))).mean()
            covs.append(inside)
        return np.array(covs)

    import numpy as np
    taus = np.linspace(0.6, 2.0, 50)
    best_tau, best_err = 1.0, 1e9
    target = np.array(conf_levels)
    for t in taus:
        e = np.mean((coverage(t) - target)**2)
        if e < best_err:
            best_err, best_tau = e, float(t)
    return best_tau

@torch.no_grad()
def reliability_curve_dual(
    model, loader, device, ds_all,
    conf_levels=(0.5, 0.68, 0.8, 0.9, 0.95),
    T: int = 50,
    out_dir: str = ".",
    tag: str = "val",
    temp_scale=None,
    df: float = 4.0
):
    """
    可信度覆盖曲线：同一张图画两套：
      - Gaussian：mu ± z * std_pred
      - Student-t：mu ± q_t(df) * scale

    其中：
      std_pred 来自 mc_predict_loader 的第二返回（预测分布总 std）
      scale 来自 mc_predict_loader(return_scale=True) 的第三返回（t 的 scale σ）
    """
    import os, numpy as np, matplotlib.pyplot as plt
    from scipy.stats import norm
    from scipy.stats import t as student_t

    os.makedirs(out_dir, exist_ok=True)

    # 1) 真值（物理单位）
    y_true = _gather_val_truth_denorm(loader, ds_all)  # (N,3)

    # 2) 预测：mean + std_pred + scale（标准化空间）
    mean_n, std_pred_n, scale_n = mc_predict_loader(
        model, loader, device,
        T=T, temp_scale=temp_scale,
        df=df,
        return_scale=True,
        dropout_only=True
    )

    # 3) 转物理单位
    mean_d = mean_n * ds_all.Y_std[None, :] + ds_all.Y_mean[None, :]
    std_pred_d = std_pred_n * ds_all.Y_std[None, :]   # 预测分布总 std（物理）
    scale_d    = scale_n    * ds_all.Y_std[None, :]   # t 的 scale σ（物理）

    y_true     = np.asarray(y_true, dtype=np.float64)
    mean_d     = np.asarray(mean_d, dtype=np.float64)
    std_pred_d = np.asarray(std_pred_d, dtype=np.float64)
    scale_d    = np.asarray(scale_d, dtype=np.float64)

    alphas = np.array(conf_levels, dtype=np.float64)  # (K,)

    # Gaussian quantile
    z = norm.ppf((1.0 + alphas) / 2.0)[:, None, None]      # (K,1,1)
    inside_g = ((y_true[None, :, :] >= mean_d[None, :, :] - z * std_pred_d[None, :, :]) &
                (y_true[None, :, :] <= mean_d[None, :, :] + z * std_pred_d[None, :, :])).mean(axis=1)  # (K,3)

    # Student-t quantile
    q = student_t.ppf((1.0 + alphas) / 2.0, df)[:, None, None]
    inside_t = ((y_true[None, :, :] >= mean_d[None, :, :] - q * scale_d[None, :, :]) &
                (y_true[None, :, :] <= mean_d[None, :, :] + q * scale_d[None, :, :])).mean(axis=1)  # (K,3)

    # ---- plot: 同图两套曲线 ----
    plt.figure(figsize=(6.2, 4.4))

    names = [r"$V_p$",r"$V_s$",r"$\rho$"]
    for i, name in enumerate(names):
        plt.plot(alphas, inside_g[:, i], marker="o", linestyle="-",  label=f"{name}  Gaussian(z·std_pred)")
        plt.plot(alphas, inside_t[:, i], marker="s", linestyle="--", label=f"{name}  Student-t(q·scale)")

    plt.plot(alphas, alphas, "k:", label="Ideal")

    plt.xlabel("Nominal confidence")
    plt.ylabel("Empirical coverage")
    plt.ylim(0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8, ncol=1)

    fn = os.path.join(out_dir, f"reliability_curve_{tag}_dual.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=220)
    plt.close()
    print("[SAVE]", fn)

    # 同时返回数值，方便你打印/写表
    return {
        "alphas": alphas,
        "inside_gaussian": inside_g,  # (K,3)
        "inside_student_t": inside_t  # (K,3)
    }




@torch.no_grad()
def _gather_val_truth_denorm(val_loader, ds_all):
    import numpy as np
    ys = []
    for batch in val_loader:
        if len(batch) == 4:
            _, y, _, _ = batch
        elif len(batch) == 3:
            _, y, _ = batch
        else:
            raise ValueError(f"_gather_val_truth_denorm: unexpected batch size {len(batch)}")
        ys.append(ds_all.denormalize_y(y).cpu().numpy())
    return np.concatenate(ys, axis=0)



@torch.no_grad()
def _gather_val_flags(val_loader):
    """
    收集所有样本是否属于井附近的标记，兼容 3/4 元组。
    """
    flags = []
    for batch in val_loader:
        if len(batch) == 4:
            _, _, _, meta = batch
        elif len(batch) == 3:
            _, _, meta = batch
        else:
            raise ValueError(f"_gather_val_flags: unexpected batch size {len(batch)}")

        for m in meta:
            # meta = (l, t, tau, is_well)
            if isinstance(m, (list, tuple)) and len(m) >= 4:
                flags.append(bool(m[3]))
            else:
                flags.append(False)
    return np.array(flags, dtype=bool)


def _ricker_vec(L=101, dt=0.001, fdom=45.0):
    import numpy as np
    t = np.arange(L)*dt - (L*dt)/2
    w = (1 - 2*(np.pi*fdom*t)**2) * np.exp(-(np.pi*fdom*t)**2)
    return w.astype(np.float32)


@torch.no_grad()
def well_vertical_resolution_check(model, ds, device, l, t, out_dir,
                                   Tmc: int = 30,
                                   fdom: float = 45.0,
                                   dt: float = 0.001,
                                   tag: str = "well_check",
                                   temp_scale=None,
                                   bl_mode: str = "ricker",     # "ricker" / "soft_bandpass"
                                   bl_taper: float = 0.25,
                                   bl_bw_frac: float = 0.90,
                                   spec_norm: bool = False,
                                   df: float = 4.0):
    """
    ✅ 2.5D 口径：输入构造为 [B, A, line_ctx, win]
    ✅ 中心点兼容版：
      - 当前模型输出 (mu_attr, chol_params, d_rec, kl)
      - 取中心时间点 t0 = win//2
      - 由联合协方差对角线得到 ±1σ
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from numpy.fft import rfft, rfftfreq
    from scipy.signal import fftconvolve, correlate
    from scipy.stats import pearsonr
    import torch

    os.makedirs(out_dir, exist_ok=True)
    df_use = float(getattr(model, "student_df", df))
    # ---------- 小工具 ----------
    def _ricker_vec(L=101, dt=0.001, fdom=45.0):
        tt = (np.arange(L, dtype=np.float32) - L // 2) * dt
        x = np.pi * fdom * tt
        w = (1.0 - 2.0 * x ** 2) * np.exp(-x ** 2)
        return w.astype(np.float32)

    def _normalize_wavelet_energy(w: np.ndarray, eps=1e-12):
        e = float(np.sqrt(np.sum(w * w)) + eps)
        return (w / e).astype(np.float32)

    def _fft_soft_bandpass_1d(y: np.ndarray, dt: float, f_low: float, f_high: float, taper: float = 0.25):
        y = np.asarray(y, dtype=np.float32)
        n = y.size
        if n < 4:
            return y.copy()
        m = float(y.mean())
        x = y - m

        X = np.fft.rfft(x)
        f = np.fft.rfftfreq(n, d=dt)

        bw = max(1e-6, float(f_high - f_low))
        tw = float(taper) * bw

        w = np.zeros_like(f, dtype=np.float32)

        core = (f >= (f_low + tw)) & (f <= (f_high - tw))
        w[core] = 1.0

        left = (f >= f_low) & (f < (f_low + tw))
        if np.any(left):
            u = (f[left] - f_low) / max(tw, 1e-6)
            w[left] = 0.5 - 0.5 * np.cos(np.pi * u)

        right = (f > (f_high - tw)) & (f <= f_high)
        if np.any(right):
            u = (f_high - f[right]) / max(tw, 1e-6)
            w[right] = 0.5 - 0.5 * np.cos(np.pi * u)

        Xf = X * w
        xr = np.fft.irfft(Xf, n=n).astype(np.float32)
        return xr + m

    def _bandlimit_true(y: np.ndarray, dt: float, fdom: float, mode: str):
        y = np.asarray(y, dtype=np.float32)

        mode = str(mode).lower()
        if mode == "soft_bandpass":
            nyq = 0.5 / float(dt)
            bw = max(1e-6, float(bl_bw_frac) * float(fdom))
            f_low = max(0.0, float(fdom) - 0.5 * bw)
            f_high = min(nyq * 0.999, float(fdom) + 0.5 * bw)
            return _fft_soft_bandpass_1d(y, dt=dt, f_low=f_low, f_high=f_high, taper=float(bl_taper))

        w = _ricker_vec(L=101, dt=dt, fdom=fdom)
        w = _normalize_wavelet_energy(w)

        m = float(y.mean())
        x = y - m

        pad = len(w) // 2
        if pad > 0:
            xpad = np.pad(x, (pad, pad), mode="reflect")
        else:
            xpad = x

        ypad = fftconvolve(xpad, w, mode="same").astype(np.float32)
        if pad > 0:
            y_bl = ypad[pad:-pad]
        else:
            y_bl = ypad
        return y_bl + m

    def _spectrum(y: np.ndarray, dt_use: float):
        y = np.asarray(y, dtype=np.float32)
        y = y - y.mean()
        Yf = np.abs(rfft(y))
        f = rfftfreq(y.size, d=dt_use)

        p = Yf + 1e-12
        centroid = float((f * p).sum() / p.sum())

        th = Yf.max() * (10 ** (-6 / 20))
        above = np.where(Yf >= th)[0]
        if above.size >= 2:
            bw_6db = float(f[above[-1]] - f[above[0]])
        else:
            bw_6db = 0.0
        return f, Yf, centroid, bw_6db

    def _ncc_peak(x: np.ndarray, y: np.ndarray):
        x = x.astype(np.float32) - np.float32(x.mean())
        y = y.astype(np.float32) - np.float32(y.mean())
        if x.std() < 1e-8 or y.std() < 1e-8:
            return 0.0, 0
        xz = x / (x.std() + 1e-8)
        yz = y / (y.std() + 1e-8)
        c = correlate(xz, yz, mode="full")
        lags = np.arange(-len(y) + 1, len(x))
        k = int(np.argmax(c))
        return float(c[k] / len(x)), int(lags[k])

    # ---------- 边界 & 参数 ----------
    Ls, Ts, A_all, N_stack = ds.stack.shape
    assert 0 <= l < Ls and 0 <= t < Ts, "井位越界"
    h = ds.win // 2

    line_ctx = int(getattr(ds, "line_ctx", 1))
    if line_ctx < 1:
        line_ctx = 1
    r = line_ctx // 2

    tau_stride = int(getattr(ds, "time_stride", 1))
    if tau_stride < 1:
        tau_stride = 1

    # ✅ 频谱用的 dt（考虑 stride）
    dt_eff = float(dt) * float(tau_stride)

    # ---------- angles_idx -> array ----------
    ang = getattr(ds, "angles_idx", None)
    if ang is None:
        ang_idx = None
        A_sel = A_all
        X_mean_all = np.asarray(ds.X_mean, dtype=np.float32)
        X_std_all = np.asarray(ds.X_std, dtype=np.float32)
    elif isinstance(ang, slice):
        ang_idx = np.arange(A_all, dtype=np.int64)[ang]
        A_sel = int(len(ang_idx))
        X_mean_all = np.asarray(ds.X_mean, dtype=np.float32)
        X_std_all = np.asarray(ds.X_std, dtype=np.float32)
    else:
        ang_idx = np.asarray(ang, dtype=np.int64).reshape(-1)
        A_sel = int(len(ang_idx))
        X_mean_all = np.asarray(ds.X_mean, dtype=np.float32)
        X_std_all = np.asarray(ds.X_std, dtype=np.float32)

    use_angle_time = (X_mean_all.ndim == 2)

    # ---------- 真值（Mod） ----------
    Y = ds.mod[l, t, ds.props_idx, :].astype(np.float32)
    if Y.ndim == 2 and Y.shape[0] == 3:
        Y = Y.T
    elif Y.ndim == 2 and Y.shape[1] == 3:
        pass
    else:
        raise ValueError(f"Unexpected Mod shape at well: {Y.shape}, expect (3,N) or (N,3)")
    N = int(Y.shape[0])
    assert N > 2 * h + 1, "井剖面长度太短，不足以支撑当前 win。"

    # ---------- Band-limited True（全长生成，再采样） ----------
    Y_bl = np.empty_like(Y)
    for i in range(3):
        Y_bl[:, i] = _bandlimit_true(Y[:, i], dt=float(dt), fdom=float(fdom), mode=str(bl_mode))

    # ---------- 2.5D：line 索引（固定不随 tau 变） ----------
    l0 = max(0, l - r)
    l1 = min(Ls - 1, l + r)
    ls = list(range(l0, l1 + 1))
    while len(ls) < line_ctx:
        if ls[0] > 0:
            ls = [ls[0] - 1] + ls
        elif ls[-1] < Ls - 1:
            ls = ls + [ls[-1] + 1]
        else:
            ls = [ls[0]] * line_ctx
            break
    if len(ls) > line_ctx:
        mid = len(ls) // 2
        half = line_ctx // 2
        ls = ls[mid - half: mid - half + line_ctx]
    ls_idx = np.asarray(ls, dtype=np.int64)

    # ---------- tau_list（与训练一致） ----------
    tau_list = list(range(h, N - h, tau_stride))
    if len(tau_list) == 0:
        print(f"[WARN] no tau windows at (l={l}, t={t}) with win={ds.win}, stride={tau_stride}")
        return

    # ---------- 构造 2.5D 输入 Xb ----------
    # Full-depth well plot must use exactly the same input channels as training.
    X_list = []
    for tau in tau_list:
        Xpatch = ds._get_x_patch_25d(int(l), int(t), int(tau))
        if ds.X_mean.ndim == 2:
            Xn = (Xpatch - ds.X_mean[:, None, :]) / ds.X_std[:, None, :]
        else:
            Xn = (Xpatch - ds.X_mean[:, None, None]) / ds.X_std[:, None, None]
        X_list.append(torch.from_numpy(Xn.astype(np.float32)).float())
    Xb = torch.stack(X_list, 0).to(device)

    T_eff = int(Xb.shape[0])
    depth_axis = np.asarray(tau_list, dtype=np.int64)

    # ---------- MC 预测（μ/σ），并反归一化 ----------
    was_training = bool(model.training)
    model.train()

    mu_samples = []
    scale_samples = []

    try:
        for _ in range(int(Tmc)):
            out = model(Xb, return_kl=False) if "return_kl" in model.forward.__code__.co_varnames else model(Xb)
            if not (isinstance(out, (tuple, list)) and len(out) >= 3):
                raise RuntimeError(
                    "[well_vertical_resolution_check] Expected model output like "
                    "(mu_attr, chol_params, d_rec[, kl])"
                )

            mu_attr = out[0]
            chol_params = out[1]

            if mu_attr.dim() != 3 or mu_attr.size(-1) != 3:
                raise RuntimeError(f"[well_vertical_resolution_check] mu_attr bad shape={tuple(mu_attr.shape)}")
            if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                raise RuntimeError(f"[well_vertical_resolution_check] chol_params bad shape={tuple(chol_params.shape)}")

            t0 = int(mu_attr.shape[1] // 2)

            mu_c_n = mu_attr[:, t0, :]                       # [T_eff,3]
            chol_c = chol_params[:, t0, :].unsqueeze(1)      # [T_eff,1,6]

            L_c = build_scale_tril_3x3(chol_c)               # [T_eff,1,3,3]
            scale_c = scale_tril_to_scale_matrix(L_c)                   # [T_eff,1,3,3]
            var_c_n = torch.diagonal(scale_c, dim1=-2, dim2=-1).squeeze(1)  # [T_eff,3]
            sd_c_n = torch.sqrt(torch.clamp(var_c_n, min=1e-12))

            mu_samples.append(mu_c_n.detach().cpu())
            scale_samples.append(sd_c_n.detach().cpu())

    finally:
        model.train(was_training) if was_training else model.eval()

    mu_stack = torch.stack(mu_samples, axis=0)           # [Tmc,T_eff,3]
    scale_stack = torch.stack(scale_samples, axis=0)     # [Tmc,T_eff,3]

    mu_mean_n = mu_stack.mean(axis=0)                    # [T_eff,3]
    var_epi_n = mu_stack.var(axis=0, unbiased=False)     # [T_eff,3]
    mean_var_ale_n = (scale_stack ** 2).mean(axis=0) * (float(df) / (float(df) - 2.0) if float(df) > 2.0 else 1.0)
    std_n = torch.sqrt(torch.clamp(var_epi_n + mean_var_ale_n, min=1e-12))  # [T_eff,3]

    Y_mean_t = torch.as_tensor(ds.Y_mean, dtype=mu_mean_n.dtype).view(1, 3)
    Y_std_t = torch.as_tensor(ds.Y_std, dtype=mu_mean_n.dtype).view(1, 3)

    MU = (mu_mean_n * Y_std_t + Y_mean_t).cpu().numpy()
    SD = (std_n * Y_std_t).cpu().numpy()

    # ---------- True/BL True：采样到 tau_list 对齐 ----------
    Yc = Y[np.asarray(tau_list, dtype=np.int64), :]
    Y_blc = Y_bl[np.asarray(tau_list, dtype=np.int64), :]

    n = min(T_eff, Yc.shape[0], Y_blc.shape[0], MU.shape[0], SD.shape[0], depth_axis.shape[0])
    depth_axis = depth_axis[:n]
    MU = MU[:n]
    SD = SD[:n]
    Yc = Yc[:n]
    Y_blc = Y_blc[:n]

    labs = [r"$V_p$",r"$V_s$",r"$\rho$"]

    # ========== 1) 剖面对比 ==========
    plt.figure(figsize=(10, 8))
    for i in range(3):
        ax = plt.subplot(1, 3, i + 1)
        ax.plot(Yc[:, i], depth_axis, 'k-', lw=1.0, label="True")
        ax.plot(Y_blc[:, i], depth_axis, 'g-', lw=1.0, label=f"Band-limited True ({bl_mode})")
        ax.plot(MU[:, i], depth_axis, 'y-', lw=1.4, label="Pred μ")
        ax.fill_betweenx(depth_axis, MU[:, i] - SD[:, i], MU[:, i] + SD[:, i], alpha=0.25, label="±1σ")
        ax.set_title(labs[i])
        ax.grid(alpha=.3)
        ax.invert_yaxis()
        if i == 0:
            ax.legend(loc="best")
    plt.tight_layout()
    f1 = os.path.join(out_dir, f"{tag}_vres_l{l}_t{t}.png")
    plt.savefig(f1, dpi=220, bbox_inches="tight")
    plt.close()

    # ========== 2) 幅度谱 ==========
    plt.figure(figsize=(12, 8))
    for i in range(3):
        fT, ST, cT, bwT = _spectrum(Yc[:, i], dt_eff)
        fB, SB, cB, bwB = _spectrum(Y_blc[:, i], dt_eff)
        fP, SP, cP, bwP = _spectrum(MU[:, i], dt_eff)

        if spec_norm:
            STp = ST / (ST.max() + 1e-12)
            SBp = SB / (SB.max() + 1e-12)
            SPp = SP / (SP.max() + 1e-12)
        else:
            STp, SBp, SPp = ST, SB, SP

        ax = plt.subplot(3, 1, i + 1)
        ax.plot(fT, STp, label="True")
        ax.plot(fB, SBp, label=f"Band-limited True ({bl_mode})")
        ax.plot(fP, SPp, label="Pred μ")
        ax.set_xlim(0, 1.0 / (2 * dt_eff))
        ax.set_ylabel("Amplitude" + (" (norm)" if spec_norm else ""))
        ax.grid(alpha=.3)
        ax.set_title(
            f"{labs[i]}  Centroid[Hz]: True={cT:.1f}, BL={cB:.1f}, Pred={cP:.1f} | "
            f"-6dB BW[Hz]: True={bwT:.1f}, BL={bwB:.1f}, Pred={bwP:.1f} | dt_eff={dt_eff:g}"
        )
        if i == 0:
            ax.legend(loc="upper right")
    plt.xlabel("Frequency (Hz)")
    plt.tight_layout()
    f2 = os.path.join(out_dir, f"{tag}_spectra_l{l}_t{t}.png")
    plt.savefig(f2, dpi=220, bbox_inches="tight")
    plt.close()

    # ========== 3) NCC ==========
    plt.figure(figsize=(12, 4))
    for i in range(3):
        ncc, lag = _ncc_peak(MU[:, i], Yc[:, i])
        lag_raw = int(lag * tau_stride)

        x = MU[:, i] - MU[:, i].mean()
        yv = Yc[:, i] - Yc[:, i].mean()
        x /= (x.std() + 1e-8)
        yv /= (yv.std() + 1e-8)
        c = correlate(x, yv, mode="full") / len(x)
        lags = np.arange(-len(yv) + 1, len(x))

        ax = plt.subplot(1, 3, i + 1)
        ax.plot(lags, c)
        ax.axvline(lag, color='r', ls='--', label=f"lag={lag} (raw≈{lag_raw})")
        ax.set_title(f"NCC — {labs[i]} peak={ncc:.3f} lag={lag} (raw≈{lag_raw})")
        ax.grid(alpha=.3)
        ax.legend()
    plt.tight_layout()
    f3 = os.path.join(out_dir, f"{tag}_ncc_l{l}_t{t}.png")
    plt.savefig(f3, dpi=220, bbox_inches="tight")
    plt.close()

    # ========== 4) 数值指标 ==========
    mets = []
    for i in range(3):
        rmse = float(np.sqrt(np.mean((MU[:, i] - Yc[:, i]) ** 2)))
        r, _ = pearsonr(MU[:, i], Yc[:, i])
        ncc, lag = _ncc_peak(MU[:, i], Yc[:, i])
        lag_raw = int(lag * tau_stride)
        _, _, cP, bwP = _spectrum(MU[:, i], dt_eff)
        mets.append((labs[i], rmse, r, ncc, lag, lag_raw, cP, bwP))

    txt = os.path.join(out_dir, f"{tag}_metrics_l{l}_t{t}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("Channel, RMSE, Pearson_r, NCC_peak, NCC_lag[subsample], NCC_lag[raw], "
                "SpectralCentroid[Hz], BW_-6dB[Hz]\n")
        for (name, rmse, r, ncc, lag, lag_raw, cP, bwP) in mets:
            f.write(f"{name}, {rmse:.6f}, {r:.6f}, {ncc:.6f}, {lag}, {lag_raw}, {cP:.2f}, {bwP:.2f}\n")

    print("[SAVE]", f1)
    print("[SAVE]", f2)
    print("[SAVE]", f3)
    print("[SAVE]", txt)



import os, random
from collections import defaultdict

def _group_indices_by_lt(ds, indices):
    g = defaultdict(list)
    for idx in indices:
        l, t, tau = ds.samples[int(idx)]
        g[(int(l), int(t))].append(int(idx))
    for k in g:
        g[k].sort(key=lambda ii: int(ds.samples[ii][2]))
    return g

def build_section_indices_for_trace(ds_all, t_fixed: int):
    """
    固定 trace=t_fixed，收集 (line=l, tau) 的样本索引，构成 line–time 网格。

    返回：
      l_list:   sorted unique lines
      tau_list: sorted unique taus
      valid_gidx: 按 (li, tj) 扫描顺序排列的 global idx（稳定！）
      valid_pos:  与 valid_gidx 对齐的 (li, tj)
      grid_idx:   [L, Nt] full-grid 映射（缺失=-1），便于检查/可视化
      missing:    缺失点数量（missing>0 基本必然块状）
    """
    import numpy as np

    if not hasattr(ds_all, "samples"):
        raise RuntimeError("[B2] ds_all.samples 不存在。")

    samples = np.asarray(ds_all.samples)  # [N,3] -> (l,t,tau)
    l_arr   = samples[:, 0].astype(np.int64)
    t_arr   = samples[:, 1].astype(np.int64)
    tau_arr = samples[:, 2].astype(np.int64)

    mask = (t_arr == int(t_fixed))
    idxs = np.where(mask)[0]
    if idxs.size == 0:
        return [], [], [], [], None, 0

    # 轴
    l_list   = np.unique(l_arr[idxs]);   l_list.sort()
    tau_list = np.unique(tau_arr[idxs]); tau_list.sort()

    L, Nt = int(l_list.size), int(tau_list.size)
    l2i   = {int(v): i for i, v in enumerate(l_list.tolist())}
    tau2i = {int(v): j for j, v in enumerate(tau_list.tolist())}

    # full-grid 映射：缺失=-1
    grid_idx = -np.ones((L, Nt), dtype=np.int64)

    dup = 0
    for gi in idxs:
        li = l2i[int(l_arr[gi])]
        tj = tau2i[int(tau_arr[gi])]
        if grid_idx[li, tj] >= 0:
            dup += 1
            continue
        grid_idx[li, tj] = int(gi)

    missing = int(np.sum(grid_idx < 0))
    if missing > 0:
        print(f"[B2][WARN] trace t={t_fixed}: missing={missing}/{L*Nt} (缺点越多越块状)")
    if dup > 0:
        print(f"[B2][WARN] trace t={t_fixed}: duplicated (l,tau) ignored dup={dup}")

    # ✅ 稳定顺序：按 li->tj 扫描（你永远知道 k 对应哪个格子）
    valid_pos = np.argwhere(grid_idx >= 0)                # [M,2] (li,tj)
    valid_gidx = grid_idx[grid_idx >= 0].astype(np.int64) # [M]

    return (
        l_list.tolist(),
        tau_list.tolist(),
        valid_gidx.tolist(),
        [tuple(map(int, x)) for x in valid_pos],
        grid_idx,
        missing
    )



def mc_predict_section_mean(model, ds_all, device, t_fixed: int,
                            Tmc=30, temp_scale=None,
                            batch_size=128, collate_fn=None,
                            mc_train_mode=True):
    """
    固定 trace=t_fixed，对整张 line–time 剖面做 MC 预测，输出物理空间均值剖面（full-grid 装配）。
    返回 dict:
      mean: [L, Nt, 3] (VP/VS/RHOB) 物理单位
      l_list, tau_list
      missing: 缺失点数量（full-grid 缺点会导致块状）
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset

    # -----------------------------
    # B2-FIG9-① full-grid 索引构造
    # -----------------------------
    if not hasattr(ds_all, "samples"):
        raise RuntimeError("[FIG9] ds_all.samples 不存在，无法构造 2D 剖面索引。")

    samples = np.asarray(ds_all.samples)
    l_arr   = samples[:, 0].astype(int)
    t_arr   = samples[:, 1].astype(int)
    tau_arr = samples[:, 2].astype(int)

    mask = (t_arr == int(t_fixed))
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return None

    l_list   = np.unique(l_arr[idxs]);   l_list.sort()
    tau_list = np.unique(tau_arr[idxs]); tau_list.sort()

    L, Nt = len(l_list), len(tau_list)
    l2i   = {int(v): i for i, v in enumerate(l_list)}
    tau2i = {int(v): j for j, v in enumerate(tau_list)}

    grid_idx = -np.ones((L, Nt), dtype=np.int64)  # full-grid: 缺点=-1
    dup = 0
    for gi in idxs:
        ii = l2i[int(l_arr[gi])]
        jj = tau2i[int(tau_arr[gi])]
        if grid_idx[ii, jj] >= 0:
            dup += 1
            continue
        grid_idx[ii, jj] = int(gi)

    missing = int(np.sum(grid_idx < 0))
    if missing > 0:
        print(f"[FIG9][WARN] section not full grid: missing={missing}/{L*Nt} -> 图可能块状/断裂")
    if dup > 0:
        print(f"[FIG9][WARN] duplicated (l,tau) ignored: dup={dup}")

    # 只跑 valid 点（顺序固定）
    valid_pos = np.argwhere(grid_idx >= 0)             # [M,2] (li, tj)
    valid_gidx = grid_idx[grid_idx >= 0].astype(int)   # [M]
    M = int(valid_gidx.shape[0])
    if M == 0:
        return None

    sub = Subset(ds_all, valid_gidx.tolist())
    loader = DataLoader(
        sub,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_fn
    )

    # -----------------------------
    # B2-FIG9-② MC 模式：建议 train() 做 MC（dropout/BNN更像MC）
    # -----------------------------
    prev_train = model.training
    if bool(mc_train_mode):
        model.train()
    else:
        model.eval()

    mean_n, std_n = mc_predict_loader(model, loader, device, T=int(Tmc), temp_scale=temp_scale)

    # 恢复模型状态
    model.train(prev_train)

    # 还原到物理空间（均值）
    mean_d = mean_n * ds_all.Y_std[None, :] + ds_all.Y_mean[None, :]

    # -----------------------------
    # B2-FIG9-③ pack 回 full-grid
    # -----------------------------
    C = mean_d.shape[1]
    sec_mean = np.full((L, Nt, C), np.nan, dtype=np.float32)

    # mean_d 的顺序 == loader 的顺序 == valid_gidx 的顺序
    for k, (li, tj) in enumerate(valid_pos):
        sec_mean[int(li), int(tj), :] = mean_d[k, :]

    return {"mean": sec_mean, "l_list": l_list.tolist(), "tau_list": tau_list.tolist(), "missing": missing}

def mc_predict_section_mean_fullgrid(
    model, ds_all, device, t_fixed: int, l_list_full, tau_list_full,
    Tmc=30, temp_scale=None, batch_size=128, collate_fn=None,
    mc_train_mode=True, ctx_mode="none", keep_k=3,
):
    """Stream the full grid; GPU storage is bounded by one batch.

    Full trained context is the default. Context substitutions are optional
    diagnostics, not the default manuscript prediction protocol.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    if int(Tmc) < 1 or int(batch_size) < 1:
        raise ValueError("Tmc and batch_size must be positive")
    if ctx_mode not in ("none", "center_repeat", "mid3_keep"):
        raise ValueError(f"Unknown context mode: {ctx_mode}")
    ls, ts = list(map(int,l_list_full)), list(map(int,tau_list_full))
    samples = [(l,int(t_fixed),tau) for l in ls for tau in ts]
    if not samples:
        raise ValueError("Empty full-grid section")
    loader = DataLoader(FullGridDatasetForSection(ds_all,samples),
        batch_size=int(batch_size),shuffle=False,num_workers=0,
        pin_memory=(torch.device(device).type == "cuda"),collate_fn=collate_fn)
    result = np.empty((len(samples),3),dtype=np.float32)
    previous = model.training
    model.train(bool(mc_train_mode))
    offset = 0
    try:
        with torch.no_grad():
            for batch in loader:
                X = batch[0].to(device,non_blocking=True)
                if ctx_mode != "none" and X.ndim >= 4:
                    lc = int(X.shape[2]); mid = lc//2
                    transformed = X[:,:,mid:mid+1,:].repeat(1,1,lc,1)
                    if ctx_mode == "mid3_keep":
                        k = max(1,int(keep_k))
                        if k%2 == 0: k += 1
                        k = min(k,lc if lc%2 else max(1,lc-1))
                        lo,hi = max(0,mid-k//2),min(lc,mid+k//2+1)
                        transformed[:,:,lo:hi,:] = X[:,:,lo:hi,:]
                    X = transformed
                running = None
                for _ in range(int(Tmc)):
                    out = model(X,return_kl=False)
                    mu = out[0]
                    if mu.ndim == 3: mu = mu[:,mu.shape[1]//2,:]
                    if mu.ndim != 2 or mu.shape[-1] != 3:
                        raise RuntimeError(f"Unexpected mean shape: {tuple(mu.shape)}")
                    running = mu.clone() if running is None else running.add_(mu)
                mean = running/float(Tmc)
                ym = torch.as_tensor(ds_all.Y_mean,device=mean.device,dtype=mean.dtype)
                ys = torch.as_tensor(ds_all.Y_std,device=mean.device,dtype=mean.dtype)
                physical = (mean*ys+ym).detach().float().cpu().numpy()
                result[offset:offset+len(physical)] = physical
                offset += len(physical)
                del X,out,mu,running,mean,physical
    finally:
        model.train(previous)
    if offset != len(samples) or not np.isfinite(result).all():
        raise RuntimeError("Incomplete or nonfinite full-grid prediction")
    return {"mean":result.reshape(len(ls),len(ts),3),
            "l_list":ls,"tau_list":ts,"missing":0}

def plot_section_mean_fig9_single_paper(
    sec,
    out_png,
    dt=0.001,
    prop_names=(r"$V_p$",r"$V_s$",r"$\rho$"),
    prop_units=("m/s", "m/s", "g/cc"),
    fontsize=11,
    interpolation="bilinear",
    tmin_ms=15.0,
    tmax_ms=100.0,
    use_index_x=True,
    well_xs=None,
    well_marks=None,
    well_style="--",
    well_lw=1.0,
    well_alpha=0.9,
    well_label=True,
    well_label_on="bottom",
    well_label_fontsize=None,
    x_irregular=None,
    save_anomaly=True,
    anomaly_png=None,
):
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    if sec is None or (not isinstance(sec, dict)) or ("mean" not in sec):
        print("[FIG9][WARN] sec invalid or no 'mean'.")
        return

    M = np.asarray(sec["mean"])          # [L, Nt, 3]
    l_list = sec.get("l_list", None)
    tau_list = sec.get("tau_list", None)

    if l_list is None or tau_list is None:
        print("[FIG9][WARN] sec has no l_list/tau_list.")
        return

    if len(l_list) < 2 or len(tau_list) < 2:
        print("[FIG9][WARN] section too small to plot.")
        return

    if M.ndim != 3 or M.shape[2] < 3:
        print(f"[FIG9][WARN] sec['mean'] shape bad: {M.shape}, expect [L,Nt,3].")
        return

    # -----------------------------
    # 时间轴：tau -> ms
    # -----------------------------
    tau_arr = np.asarray(tau_list, dtype=np.float32)
    t_ms_all = tau_arr * float(dt) * 1000.0

    # -----------------------------
    # 时间裁剪
    # -----------------------------
    lo = float(min(tmin_ms, tmax_ms))
    hi = float(max(tmin_ms, tmax_ms))

    msk = (t_ms_all >= lo) & (t_ms_all <= hi)
    if int(msk.sum()) >= 2:
        t_ms = t_ms_all[msk]
        M_use = M[:, msk, :]
    else:
        print(f"[FIG9][WARN] time mask empty for [{lo},{hi}]ms, fallback to full.")
        t_ms = t_ms_all
        M_use = M

    # -----------------------------
    # x 轴：索引 or 实际 line
    # -----------------------------
    L = int(M_use.shape[0])
    if use_index_x:
        x0, x1 = 0.0, float(L - 1)
    else:
        x0, x1 = float(l_list[0]), float(l_list[-1])

    extent = [x0, x1, float(t_ms[-1]), float(t_ms[0])]

    # -----------------------------
    # robust color limits
    # -----------------------------
    def robust_limits(img2d, qlo=2.0, qhi=98.0):
        x = img2d[np.isfinite(img2d)]
        if x.size < 10:
            if np.isfinite(img2d).any():
                return float(np.nanmin(img2d)), float(np.nanmax(img2d))
            return 0.0, 1.0
        vmin = float(np.percentile(x, qlo))
        vmax = float(np.percentile(x, qhi))
        if vmax <= vmin:
            vmin, vmax = float(np.nanmin(x)), float(np.nanmax(x))
        margin = 0.03 * (vmax - vmin + 1e-12)
        return vmin - margin, vmax + margin

    # -----------------------------
    # 核心绘图函数
    # -----------------------------
    def _plot_one(save_path, make_anomaly=False):
        plt.rcParams.update({
            "font.size": fontsize,
            "axes.titlesize": fontsize,
            "axes.labelsize": fontsize,
            "xtick.labelsize": fontsize - 1,
            "ytick.labelsize": fontsize - 1,
        })

        fig = plt.figure(figsize=(7.9, 9.8), constrained_layout=True)
        gs = fig.add_gridspec(3, 1, hspace=0.10)

        axes, ims = [], []
        for r, name in enumerate(prop_names):
            ax = fig.add_subplot(gs[r, 0])
            axes.append(ax)

            img = M_use[:, :, r].T  # [Nt, L]

            if make_anomaly:
                img = img - np.nanmean(img, axis=1, keepdims=True)

            vmin, vmax = robust_limits(img, 2, 98)

            im = ax.imshow(
                img,
                aspect="auto",
                extent=extent,
                origin="upper",
                vmin=vmin,
                vmax=vmax,
                interpolation=interpolation
            )
            ims.append(im)

            # ===== 改动1：去掉左上角 (a)(b)(c) 和 VP/VS/RHOB =====
            # 原来的 ax.text(...) 整段删掉

            # ===== 改动2：每个小图顶部中间写 VP / VS / RHOB =====
            title_nm = f"{name}"
            if make_anomaly:
                title_nm += " (anomaly)"
            ax.set_title(title_nm, loc="center", pad=6, fontsize=fontsize + 1)

            # ===== 改动3：去掉井位虚线和井名 =====
            # 不再画 ax.axvline(...)
            # 不再画井名文字

            ax.set_ylabel("Time (ms)")
            if r < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Line (index)" if use_index_x else "Distance (m)")

                if (x_irregular == "ticks") and (not use_index_x):
                    xvals = np.asarray(l_list, dtype=float)
                    n = len(xvals)
                    k = min(7, n)
                    idxs = np.linspace(0, n - 1, k).round().astype(int)
                    idxs = np.unique(idxs)
                    ax.set_xticks(xvals[idxs])
                    ax.set_xticklabels([f"{v:.0f}" for v in xvals[idxs]])

            ax.grid(False)
            ax.set_ylim(float(hi), float(lo))

        # colorbar
        for r, (ax, im) in enumerate(zip(axes, ims)):
            cb = fig.colorbar(im, ax=ax, fraction=0.020, pad=0.015)
            unit = prop_units[r] if (prop_units is not None and r < len(prop_units)) else ""
            if unit and (not make_anomaly):
                cb.set_label(unit, rotation=90, labelpad=6)
            if make_anomaly:
                cb.set_label("Δ (relative)", rotation=90, labelpad=6)
            cb.ax.tick_params(labelsize=fontsize - 2)

        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[SAVE]", save_path)

    # normal 图
    _plot_one(out_png, make_anomaly=False)

    # anomaly 图
    if save_anomaly:
        if anomaly_png is None:
            root, ext = os.path.splitext(out_png)
            anomaly_png = root + "_anomaly" + (ext if ext else ".png")
        _plot_one(anomaly_png, make_anomaly=True)

def plot_section_mean_fig9_fullcrop(
    sec,
    out_png,
    dt=0.001,
    prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
    prop_units=("m/s", "m/s", "g/cc"),
    fontsize=12,
    interpolation="bilinear",
    dx=10.0,
    x0=11300.0,
    dpi=300,
):
    """
    Fig9 predicted section:
      x axis: Distance (m)
      y axis: Time (ms)

    sec["mean"] shape: [L, Nt, 3]

    Layout:
      3 rows × 1 column
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    if sec is None or (not isinstance(sec, dict)) or ("mean" not in sec):
        print("[FIG9-FULL][WARN] sec invalid or no 'mean'.")
        return False

    M = np.asarray(sec["mean"], dtype=np.float32)   # [L, Nt, 3]
    l_list = sec.get("l_list", None)
    tau_list = sec.get("tau_list", None)

    if l_list is None or tau_list is None:
        print("[FIG9-FULL][WARN] sec has no l_list/tau_list.")
        return False

    if M.ndim != 3 or M.shape[2] < 3:
        print(f"[FIG9-FULL][WARN] sec['mean'] shape bad: {M.shape}, expect [L,Nt,3].")
        return False

    l_arr = np.asarray(l_list, dtype=np.float32)
    tau_arr = np.asarray(tau_list, dtype=np.float32)

    # =========================
    # x 轴：Distance (m)
    # =========================
    x_vals = float(x0) + l_arr * float(dx)
    x_left = float(x_vals[0])
    x_right = float(x_vals[-1])
    xlabel = "Distance (m)"

    # =========================
    # y 轴：Time (ms)
    # =========================
    t_ms = tau_arr * float(dt) * 1000.0
    y_bottom = float(t_ms[-1])
    y_top = float(t_ms[0])
    ylabel = "Time (ms)"

    extent = [x_left, x_right, y_bottom, y_top]

    def robust_limits(img2d, qlo=2.0, qhi=98.0):
        x = img2d[np.isfinite(img2d)]
        if x.size < 10:
            if np.isfinite(img2d).any():
                return float(np.nanmin(img2d)), float(np.nanmax(img2d))
            return 0.0, 1.0

        vmin = float(np.percentile(x, qlo))
        vmax = float(np.percentile(x, qhi))

        if vmax <= vmin:
            vmin, vmax = float(np.nanmin(x)), float(np.nanmax(x))

        return vmin, vmax

    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize + 2,
        "axes.labelsize": fontsize,
        "xtick.labelsize": max(fontsize - 1, 1),
        "ytick.labelsize": max(fontsize - 1, 1),
    })

    # ==========================================================
    # ✅ 改成 3 行 1 列竖向排列
    # ==========================================================
    fig, axes = plt.subplots(
        3, 1,
        figsize=(8.5, 12.5),
        constrained_layout=True
    )

    title_list = [
        r"$V_p$",
        r"$V_s$",
        r"$\rho$",
    ]

    for i, ax in enumerate(axes):
        img = M[:, :, i].T   # [Nt, L]
        vmin, vmax = robust_limits(img, 2.0, 98.0)

        im = ax.imshow(
            img,
            aspect="auto",
            extent=extent,
            origin="upper",
            interpolation=interpolation,
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_title(title_list[i], pad=8)
        ax.set_ylabel(ylabel)

        # 只在最下面一幅图显示横坐标
        if i == 2:
            ax.set_xlabel(xlabel)
        else:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)

        cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
        if prop_units is not None and i < len(prop_units):
            cb.set_label(prop_units[i], rotation=90, labelpad=6)

        ax.grid(False)

    # =========================
    # 保存
    # =========================
    out_png = os.path.abspath(str(out_png))
    out_dir = os.path.dirname(out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    if os.path.exists(out_png):
        print(f"[SAVE] {out_png} size={os.path.getsize(out_png) / 1024:.1f} KB")
        return True
    else:
        print(f"[SAVE-FAIL] {out_png}")
        return False





def run_eval_and_plots(model, ds_all, val_loader, device, args,
                       temp_scale=None,
                       train_indices=None,
                       val_indices=None,
                       cont_loader=None):
    """
    评估 + 出图（BNN-VAIM 版）

    ✅ 本版本：
      - LOOW 验证井剖面 + 随机另一口井剖面
      - Fig10: full-grid 2D 剖面（muOnly / predDist）【无后处理】
      - Fig9 : 2D mean 剖面【无后处理】
      - 加快速一致性自检（missing/finite/monotonic/file）
    """
    import os, glob
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    import torch
    from torch.utils.data import DataLoader, Subset
    from scipy.stats import t as student_t

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    # [PAPER-OUTPUT] Preserve all older experiment results. Never silently delete
    # output files; put revised-paper exports in their own directory if needed.
    # All figures below are generated using the corrected Reviewer-3 model,
    # NOT the previous manuscript checkpoint or its predictions.
    # ==========================================================
    # ✅ Quick check helpers
    # ==========================================================
    def _chk_sec(sec, name):
        p5, p50, p95 = sec["p5"], sec["p50"], sec["p95"]
        miss = int(sec.get("missing", -1))
        fin = np.isfinite(p50).mean() * 100.0
        print(f"[CHK-SEC:{name}] t0={sec.get('t0')} shape={p50.shape} finite(p50)={fin:.2f}% missing={miss}")

        # quantile monotonic check
        flat5 = p5.reshape(-1, 3)
        flat50 = p50.reshape(-1, 3)
        flat95 = p95.reshape(-1, 3)
        m = np.isfinite(flat5).all(1) & np.isfinite(flat50).all(1) & np.isfinite(flat95).all(1)
        if m.any():
            idx = np.where(m)[0]
            rng = np.random.default_rng(0)
            pick = rng.choice(idx, size=min(2000, idx.size), replace=False)
            ok = np.mean((flat5[pick] <= flat50[pick]) & (flat50[pick] <= flat95[pick]))
            print(f"[CHK-SEC:{name}] quantile monotonic ok={ok*100:.2f}% (sampled)")
        else:
            print(f"[CHK-SEC:{name}][WARN] no finite points for monotonic check")

    def _chk_file(fn):
        if not os.path.exists(fn):
            print(f"[CHK-FILE][WARN] missing: {fn}")
            return
        sz = os.path.getsize(fn)
        if sz < 10_000:
            print(f"[CHK-FILE][WARN] too small: {fn} size={sz} bytes")
        else:
            print(f"[CHK-FILE] ok: {fn} size={sz/1024:.1f} KB")

    # ==========================================================
    # ✅ B2 helper: build full-grid indices for a fixed trace t0
    # ==========================================================
    def build_section_indices_for_trace(ds, t0: int):
        """
        固定 trace=t0，构造 full-grid 网格索引：
          grid_idx: [L, Nt] 每格是 global_idx；缺失点为 -1
          l_list:   line 升序
          tau_list: tau 升序
        依赖：ds.samples: [N,3]=(l,t,tau)
        """
        if not hasattr(ds, "samples"):
            raise RuntimeError("[B2] ds.samples 不存在，无法构造 2D 剖面索引。")

        samples = np.asarray(ds.samples)
        if samples.ndim != 2 or samples.shape[1] < 3:
            raise RuntimeError(f"[B2] ds.samples 形状异常: {samples.shape}, 期望 [N,3]=(l,t,tau)")

        l_arr = samples[:, 0].astype(int)
        t_arr = samples[:, 1].astype(int)
        tau_arr = samples[:, 2].astype(int)

        mask = (t_arr == int(t0))
        idxs = np.where(mask)[0]
        if idxs.size == 0:
            return None, [], []

        l_list = np.unique(l_arr[idxs]);  l_list.sort()
        tau_list = np.unique(tau_arr[idxs]); tau_list.sort()

        L, Nt = len(l_list), len(tau_list)
        l2i = {int(v): i for i, v in enumerate(l_list)}
        tau2i = {int(v): i for i, v in enumerate(tau_list)}

        grid_idx = -np.ones((L, Nt), dtype=np.int64)
        dup = 0
        for gi in idxs:
            ii = l2i.get(int(l_arr[gi]), None)
            jj = tau2i.get(int(tau_arr[gi]), None)
            if ii is None or jj is None:
                continue
            if grid_idx[ii, jj] >= 0:
                dup += 1
                continue
            grid_idx[ii, jj] = int(gi)

        missing = int(np.sum(grid_idx < 0))
        print(f"[CHK-B2] t0={int(t0)} grid=(L={L},Nt={Nt}) valid={int(np.sum(grid_idx>=0))} missing={missing} total={L*Nt}")
        if missing > 0:
            miss_pos = np.argwhere(grid_idx < 0)
            print("[CHK-B2][WARN] missing examples (ii,jj)=", miss_pos[:10].tolist())
        if dup > 0:
            print(f"[CHK-B2][WARN] duplicated (l,tau) points ignored: dup={dup}")

        return grid_idx, l_list.tolist(), tau_list.tolist()

    # ==========================================================
    # ✅ predict section percentiles (muOnly / predDist)
    # ==========================================================
    @torch.no_grad()
    def predict_section_percentiles_fullgrid_for_trace(
            model, ds, device, t0: int,
            Tmc: int = 80,
            batch_size: int = 128,
            use_denorm: bool = True,
            temp_scale=None,
            mc_train_mode: bool = True,
            mode: str = "mu",  # "mu" or "pred"
            df: float = 6.0,
    ):
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, Subset

        assert mode in ("mu", "pred"), f"mode must be 'mu' or 'pred', got {mode}"
        df_use = float(getattr(model, "student_df", df))
        grid_idx, l_list, tau_list = build_section_indices_for_trace(ds, t0)
        if grid_idx is None:
            raise RuntimeError(f"[B2] empty section for trace t0={t0}")

        L, Nt = grid_idx.shape
        valid_pos = np.argwhere(grid_idx >= 0)  # [M,2]
        valid_gi = grid_idx[grid_idx >= 0].astype(int)  # [M]
        M = int(valid_gi.shape[0])
        missing = int(np.sum(grid_idx < 0))
        if M == 0:
            raise RuntimeError(f"[B2] trace t0={t0} has 0 valid points")

        sec_loader = DataLoader(
            Subset(ds, valid_gi.tolist()),
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            collate_fn=_collate
        )

        prev_train = model.training
        model.train() if mc_train_mode else model.eval()

        mc_samples = np.zeros((int(Tmc), M, 3), dtype=np.float32)

        def _denorm_mu_torch(mu_t: torch.Tensor) -> torch.Tensor:
            # mu_t: [B,3]
            Y_mean = torch.as_tensor(ds.Y_mean, device=mu_t.device, dtype=mu_t.dtype).view(1, -1)
            Y_std = torch.as_tensor(ds.Y_std, device=mu_t.device, dtype=mu_t.dtype).view(1, -1)
            return mu_t * Y_std + Y_mean

        try:
            for k in range(int(Tmc)):
                offset = 0

                for batch in sec_loader:
                    if len(batch) == 4:
                        X, y, y_bl, metas = batch
                    else:
                        X, y, metas = batch

                    X = X.to(device, non_blocking=True)

                    out = model(X, return_kl=True)
                    if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                        raise RuntimeError(
                            "[B2] Expected model output like (mu_attr, chol_params, d_rec, kl)"
                        )

                    extra = None
                    if isinstance(out, (tuple, list)):
                        if len(out) >= 5:
                            mu_attr, chol_params, d_rec, kl, extra = out[:5]
                        elif len(out) >= 4:
                            mu_attr, chol_params, d_rec, kl = out[:4]
                        else:
                            raise RuntimeError(f"Unexpected model output len={len(out)}")
                    else:
                        raise RuntimeError("Model output must be tuple/list")

                    # mu_attr:   [B, win, 3]
                    # chol_params:[B, win, 6]
                    if mu_attr.dim() != 3 or mu_attr.size(-1) != 3:
                        raise RuntimeError(f"[B2] mu_attr must be (B,win,3), got {tuple(mu_attr.shape)}")
                    if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                        raise RuntimeError(f"[B2] chol_params must be (B,win,6), got {tuple(chol_params.shape)}")

                    # ✅ 中心点兼容
                    tc = int(mu_attr.shape[1] // 2)

                    mu_c_n = mu_attr[:, tc, :]  # [B,3]
                    chol_c = chol_params[:, tc, :]  # [B,6]

                    if use_denorm:
                        mu_c = _denorm_mu_torch(mu_c_n)  # [B,3] phys
                    else:
                        mu_c = mu_c_n

                    if mode == "mu":
                        out_np = mu_c.detach().float().cpu().numpy()  # [B,3]
                    else:
                        # predDist: 用中心点联合 Student-t 采样
                        L_c = build_scale_tril_3x3(chol_c.unsqueeze(1)).squeeze(1)  # [B,3,3]

                        samp = sample_multivariate_student_t(
                            mu=mu_c_n,
                            scale_tril=L_c,
                            nu=df_use,
                            n_samples=1
                        )  # [1,B,3]

                        sample_c = samp.squeeze(0)
                        if use_denorm:
                            sample_c = _denorm_mu_torch(sample_c)
                        out_np = sample_c.detach().float().cpu().numpy()  # [B,3]

                    bsz = out_np.shape[0]
                    mc_samples[k, offset:offset + bsz, :] = out_np
                    offset += bsz

                if offset != M:
                    print(f"[B2][WARN] MC assemble mismatch: offset={offset} != M={M}")

        finally:
            model.train(prev_train)

        q5 = np.percentile(mc_samples, 5, axis=0)  # [M,3]
        q50 = np.percentile(mc_samples, 50, axis=0)  # [M,3]
        q95 = np.percentile(mc_samples, 95, axis=0)  # [M,3]

        p5 = np.full((L, Nt, 3), np.nan, dtype=np.float32)
        p50 = np.full((L, Nt, 3), np.nan, dtype=np.float32)
        p95 = np.full((L, Nt, 3), np.nan, dtype=np.float32)

        for m, (ii, jj) in enumerate(valid_pos):
            p5[ii, jj, :] = q5[m]
            p50[ii, jj, :] = q50[m]
            p95[ii, jj, :] = q95[m]

        print(f"[B2] full-grid section ready: t0={int(t0)} L={L} Nt={Nt} missing={missing} Tmc={int(Tmc)} mode={mode}")
        return {
            "t0": int(t0),
            "l_list": l_list,
            "tau_list": tau_list,
            "p5": p5,
            "p50": p50,
            "p95": p95,
            "missing": missing
        }

    # ==========================================================
    # ✅ Fig10 plot (NO postprocess)
    # ==========================================================
    def plot_section_percentiles_3x3(sec, out_png, dt=0.001,
                                     prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
                                     interpolation="bilinear", title_suffix=""):
        """Manuscript-v1 Fig10 style, applied to revised Reviewer-3 predictions.

        Rows: Vp, Vs, RHOB. Columns: P5, P50, P95. Within each row,
        use one identical color scale for all three quantiles.
        No smoothing or alteration of underlying prediction arrays is performed.
        """
        p5, p50, p95 = (np.asarray(sec[key], dtype=np.float32)
                       for key in ("p5", "p50", "p95"))
        l_list = np.asarray(sec["l_list"], dtype=np.float32)
        tau_list = np.asarray(sec["tau_list"], dtype=np.float32)
        if not (p5.shape == p50.shape == p95.shape):
            raise ValueError("P5, P50, P95 arrays have different shapes")
        if p50.shape[:2] != (len(l_list), len(tau_list)):
            raise ValueError("Fig10 prediction grid/axes mismatch")
        t_ms = tau_list * float(dt) * 1000.0
        extent = [float(l_list[0]), float(l_list[-1]), float(t_ms[-1]), float(t_ms[0])]
        fig, axes = plt.subplots(3, 3, figsize=(12, 10), constrained_layout=True)
        panels = ((p5, "P5"), (p50, "P50"), (p95, "P95"))
        for c, prop_name in enumerate(prop_names):
            vals = np.stack([a[:, :, c] for a in (p5, p50, p95)], axis=0)
            valid = vals[np.isfinite(vals)]
            if valid.size:
                vmin, vmax = float(valid.min()), float(valid.max())
                if vmax <= vmin:
                    vmax = vmin + 1e-6
            else:
                vmin, vmax = 0.0, 1.0
            for j, (arr, name) in enumerate(panels):
                ax = axes[c, j]
                im = ax.imshow(arr[:, :, c].T, aspect="auto", extent=extent,
                               origin="upper", vmin=vmin, vmax=vmax,
                               interpolation=interpolation)
                suffix = f" {title_suffix}" if title_suffix else ""
                ax.set_title(f"{prop_name} {name}{suffix}")
                ax.set_xlabel("Line")
                ax.set_ylabel("Time (ms)")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        fig.savefig(out_png, dpi=220)
        plt.close(fig)
        print("[SAVE][PAPER-OUTPUT]", out_png, flush=True)

    # ==========================================================
    # ✅ NEW: export Fig10 的 P50，用 Fig9 的单列排版再输出一张
    #      横轴：Distance (m)
    #      纵轴：Time (ms)，默认使用完整时间范围，与 Fig10 对齐
    # ==========================================================
    def export_p50_as_fig9_layout(
            sec, out_png,
            dt=0.001,
            prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
            prop_units=("m/s", "m/s", "g/cc"),
            fontsize=11,
            interpolation="bilinear",
            tmin_ms=None,
            tmax_ms=None,
            use_index_x=False,
            dx_eff=10.0,
            x0_m=11300.0,
    ):
        import numpy as np

        if sec is None or ("p50" not in sec):
            print("[FIG9-P50][WARN] sec invalid or no 'p50'.", flush=True)
            return False

        if "l_list" not in sec or "tau_list" not in sec:
            print("[FIG9-P50][WARN] sec has no l_list/tau_list.", flush=True)
            return False

        l_raw = np.asarray(sec["l_list"], dtype=np.float32)

        # ======================================================
        # 横轴：
        #   use_index_x=True  -> 使用 0,1,2,... 的索引
        #   use_index_x=False -> 使用 Distance (m)
        # 如果 l_list 已经是 10000+ 的距离坐标，则不再重复 x0 + l*dx
        # ======================================================
        if use_index_x:
            l_plot = list(range(len(l_raw)))
            use_index_x_for_plot = True
        else:
            if np.nanmedian(l_raw) > 5000:
                # 已经是 Distance (m)
                l_plot = l_raw.tolist()
            else:
                # line index -> Distance (m)
                l_plot = [
                    float(x0_m) + float(l) * float(dx_eff)
                    for l in l_raw
                ]
            use_index_x_for_plot = False

        sec_p50 = {
            "t0": int(sec.get("t0", 0)),
            "l_list": l_plot,
            "tau_list": list(sec["tau_list"]),
            "mean": np.asarray(sec["p50"], dtype=np.float32).copy(),
        }

        tau_arr = np.asarray(sec["tau_list"], dtype=np.float32)
        t_ms_all = tau_arr * float(dt) * 1000.0

        if tmin_ms is None:
            tmin_ms = float(np.nanmin(t_ms_all))
        if tmax_ms is None:
            tmax_ms = float(np.nanmax(t_ms_all))

        print(
            f"[FIG9-P50] x range = {l_plot[0]:.1f} -> {l_plot[-1]:.1f} | "
            f"Time range = {tmin_ms:.1f} -> {tmax_ms:.1f} ms | "
            f"use_index_x={use_index_x_for_plot}",
            flush=True
        )

        ok = plot_section_mean_fig9_single_paper(
            sec_p50,
            out_png,
            dt=dt,
            prop_names=prop_names,
            prop_units=prop_units,
            fontsize=fontsize,
            interpolation=interpolation,
            tmin_ms=tmin_ms,
            tmax_ms=tmax_ms,
            use_index_x=use_index_x_for_plot,
            save_anomaly=False,
        )

        return ok
    # ==========================================================
    # ✅ NEW: masked Gaussian fuse for section percentiles (handles NaN)
    #   - fuse along tau (time) and optional along line
    #   - enforce monotonic: p5<=p50<=p95 after fuse
    # ==========================================================
    def _gaussian_kernel_1d(radius: int, sigma: float):
        xs = np.arange(-radius, radius + 1, dtype=np.float32)
        w = np.exp(-0.5 * (xs / max(float(sigma), 1e-6)) ** 2)
        w = w / (w.sum() + 1e-12)
        return w

    def _masked_conv1d_numpy(x: np.ndarray, w: np.ndarray, axis: int):
        """
        x: ndarray, float32/float64, may contain NaN
        w: 1D kernel (K,)
        axis: convolution axis
        return: same shape as x, NaN-safe weighted average
        """
        x = x.astype(np.float32, copy=False)
        K = int(w.shape[0])
        r = K // 2

        # move axis to last for convenience
        x0 = np.moveaxis(x, axis, -1)  # [..., T]
        T = x0.shape[-1]

        m = np.isfinite(x0).astype(np.float32)
        xz = np.nan_to_num(x0, nan=0.0).astype(np.float32)

        # pad reflect on last dim
        xz = np.pad(xz, [(0,0)]*(xz.ndim-1) + [(r,r)], mode="reflect")
        m  = np.pad(m,  [(0,0)]*(m.ndim-1)  + [(r,r)], mode="reflect")

        # sliding weighted sum
        out_num = np.zeros_like(x0, dtype=np.float32)
        out_den = np.zeros_like(x0, dtype=np.float32)
        for i in range(K):
            wi = float(w[i])
            sl = slice(i, i+T)
            out_num += wi * xz[..., sl]
            out_den += wi * m[..., sl]

        out = out_num / (out_den + 1e-12)

        # where original all-NaN neighborhood => keep NaN
        out[out_den < 1e-6] = np.nan
        out = np.moveaxis(out, -1, axis)
        return out

    def fuse_section_percentiles(
        sec: dict,
        fuse_radius_tau: int = 2,
        fuse_sigma_tau: float = 1.0,
        fuse_radius_line: int = 0,
        fuse_sigma_line: float = 1.0,
        kind: str = "gaussian",
    ):
        """
        对 sec['p5'/'p50'/'p95'] 做融合，返回新 sec_fused（不改原 sec）。
        """
        assert kind in ("gaussian",), "这里先给你高斯版，最稳"
        p5  = sec["p5"].copy()
        p50 = sec["p50"].copy()
        p95 = sec["p95"].copy()

        # shape: [L, Nt, 3]
        # 1) fuse along tau axis=1
        if int(fuse_radius_tau) > 0:
            w_tau = _gaussian_kernel_1d(int(fuse_radius_tau), float(fuse_sigma_tau))
            p5  = _masked_conv1d_numpy(p5,  w_tau, axis=1)
            p50 = _masked_conv1d_numpy(p50, w_tau, axis=1)
            p95 = _masked_conv1d_numpy(p95, w_tau, axis=1)

        # 2) optional fuse along line axis=0
        if int(fuse_radius_line) > 0:
            w_l = _gaussian_kernel_1d(int(fuse_radius_line), float(fuse_sigma_line))
            p5  = _masked_conv1d_numpy(p5,  w_l, axis=0)
            p50 = _masked_conv1d_numpy(p50, w_l, axis=0)
            p95 = _masked_conv1d_numpy(p95, w_l, axis=0)

        # 3) enforce monotonic (per-pixel per-channel)
        p5n = np.minimum(p5, p50)
        p95n = np.maximum(p95, p50)
        p50n = np.minimum(np.maximum(p50, p5n), p95n)

        sec2 = dict(sec)
        sec2["p5"]  = p5n
        sec2["p50"] = p50n
        sec2["p95"] = p95n
        sec2["postprocess"] = {
            "fuse": True,
            "radius_tau": int(fuse_radius_tau),
            "sigma_tau": float(fuse_sigma_tau),
            "radius_line": int(fuse_radius_line),
            "sigma_line": float(fuse_sigma_line),
        }
        return sec2

    def plot_true_props_section_for_trace(
            ds, t0, out_png,
            l_list=None, tau_list=None,
            dt=0.001,
            prop_names=(r"$V_p$",r"$V_s$",r"$\rho$"),
            prop_units=("m/s", "m/s", "g/cc"),
            use_bl: bool = False,
            fontsize: int = 11,
            **kwargs
    ):
        import numpy as np
        import matplotlib.pyplot as plt

        interpolation = kwargs.get("interpolation", "nearest")

        # -------- pick MOD --------
        if use_bl:
            MOD = ds.mod_bl if (hasattr(ds, "mod_bl") and ds.mod_bl is not None) else ds.mod
        else:
            MOD = ds.mod
        assert MOD is not None, "ds.mod is None"

        # MOD: [L, T, 3, N]
        L_full, T_full, C, N_full = MOD.shape
        t0 = int(t0)
        assert 0 <= t0 < T_full, f"t0 out of range: t0={t0}, T={T_full}"
        assert C == 3, f"expect 3 props, got {C}"

        # -------- align to prediction grid: use l_list & tau_list --------
        if l_list is None:
            l_list = np.arange(L_full, dtype=np.int32)
        else:
            l_list = np.asarray(l_list, dtype=np.int32)

        if tau_list is None:
            # IMPORTANT: if tau_list not provided, default to full time index
            tau_list = np.arange(N_full, dtype=np.int32)
        else:
            tau_list = np.asarray(tau_list, dtype=np.int32)

        # clip/sanitize indices (avoid crash if list has boundary values)
        l_list = l_list[(l_list >= 0) & (l_list < L_full)]
        tau_list = tau_list[(tau_list >= 0) & (tau_list < N_full)]
        if l_list.size == 0 or tau_list.size == 0:
            raise RuntimeError(f"[TRUE-PLOT] empty l_list or tau_list after clipping: "
                               f"len(l_list)={len(l_list)}, len(tau_list)={len(tau_list)}")

        # -------- extract TRUE section on the same grid --------
        # raw: [L_full, 3, N_full] -> select l_list & tau_list -> [L_sel, 3, Nt_sel]
        true_sec = MOD[l_list, t0, :, :]  # [L_sel, 3, N_full]
        true_sec = true_sec[:, :, tau_list]  # [L_sel, 3, Nt_sel]
        true_sec = np.transpose(true_sec, (0, 2, 1)).astype(np.float32)  # [L_sel, Nt_sel, 3]

        L, Nt, _ = true_sec.shape

        # -------- axis: match prediction --------
        tau_arr = tau_list.astype(np.float32)
        t_ms = tau_arr * float(dt) * 1000.0
        # -------- x-axis: show absolute line if provided --------
        line_start_abs = kwargs.get("line_start_abs", None)
        if line_start_abs is not None:
            x0 = int(line_start_abs) + int(l_list[0])
            x1 = int(line_start_abs) + int(l_list[-1])
        else:
            x0 = int(l_list[0])
            x1 = int(l_list[-1])

        extent = [x0, x1, float(t_ms[-1]), float(t_ms[0])]

        plt.rcParams.update({
            "font.size": fontsize,
            "axes.titlesize": fontsize,
            "axes.labelsize": fontsize,
            "xtick.labelsize": fontsize - 1,
            "ytick.labelsize": fontsize - 1,
        })

        fig = plt.figure(figsize=(7.9, 9.8), constrained_layout=True)
        gs = fig.add_gridspec(3, 1, hspace=0.10)
        tags = ["(a)", "(b)", "(c)"]

        def robust_limits(img2d, qlo=2.0, qhi=98.0):
            x = img2d[np.isfinite(img2d)]
            if x.size < 10:
                return float(np.nanmin(img2d)), float(np.nanmax(img2d))
            vmin = np.percentile(x, qlo)
            vmax = np.percentile(x, qhi)
            if vmax <= vmin:
                vmin, vmax = float(np.nanmin(img2d)), float(np.nanmax(img2d))
            margin = 0.03 * (vmax - vmin)
            return float(vmin - margin), float(vmax + margin)

        axes, ims = [], []
        for r in range(3):
            ax = fig.add_subplot(gs[r, 0])
            axes.append(ax)

            img = true_sec[:, :, r].T  # [Nt_sel, L_sel]
            vmin, vmax = robust_limits(img, 2, 98)

            im = ax.imshow(
                img,
                aspect="auto",
                extent=extent,
                origin="upper",
                vmin=vmin,
                vmax=vmax,
                interpolation=interpolation
            )
            ims.append(im)

            ax.text(
                0.01, 0.92, f"{tags[r]} {prop_names[r]}",
                transform=ax.transAxes,
                fontsize=fontsize,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=2.0)
            )

            ax.set_ylabel("Time (ms)")
            if r < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Line")
            ax.grid(False)

        for r, (ax, im) in enumerate(zip(axes, ims)):
            cb = fig.colorbar(im, ax=ax, fraction=0.020, pad=0.015)
            unit = prop_units[r] if (prop_units is not None and r < len(prop_units)) else ""
            if unit:
                cb.set_label(unit, rotation=90, labelpad=6)
            cb.ax.tick_params(labelsize=fontsize - 2)

        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("[SAVE]", out_png)

    # ==========================================================
    # ✅ Joint posterior plotting
    #   A) one fixed sample (l,t,tau)
    #   B) global / region-wide joint density cloud
    # ==========================================================
    def _find_global_idx_for_llt(ds, l, t, tau):
        import numpy as np
        if not hasattr(ds, "samples"):
            raise RuntimeError("ds.samples not found")
        samples = np.asarray(ds.samples, dtype=int)
        m = (samples[:, 0] == int(l)) & (samples[:, 1] == int(t)) & (samples[:, 2] == int(tau))
        idx = np.where(m)[0]
        if idx.size == 0:
            return None
        return int(idx[0])

    def _pick_tau_for_lt(ds, l, t, prefer_tau=None):
        import numpy as np
        if not hasattr(ds, "samples"):
            raise RuntimeError("ds.samples not found")
        samples = np.asarray(ds.samples, dtype=int)
        m = (samples[:, 0] == int(l)) & (samples[:, 1] == int(t))
        taus = np.unique(samples[m, 2]).astype(int)
        taus.sort()
        if taus.size == 0:
            return None

        if prefer_tau is not None:
            prefer_tau = int(prefer_tau)
            return int(taus[np.argmin(np.abs(taus - prefer_tau))])

        return int(taus[len(taus) // 2])

    def _take_center_from_seq(y):
        """
        y:
          (B, win, 3) -> (B, 3)
          (B, win, 6) -> (B, 6)
          (win, 3)    -> (3,)
          (win, 6)    -> (6,)
          (B, 3)      -> (B, 3)
          (B, 6)      -> (B, 6)
        """
        import torch
        import numpy as np

        if torch.is_tensor(y):
            if y.dim() == 3:
                return y[:, y.shape[1] // 2, :]
            if y.dim() == 2 and y.shape[-1] in (3, 6):
                return y
            if y.dim() == 1 and y.shape[0] in (3, 6):
                return y
            raise RuntimeError(f"_take_center_from_seq: unexpected tensor shape={tuple(y.shape)}")
        else:
            y = np.asarray(y)
            if y.ndim == 3:
                return y[:, y.shape[1] // 2, :]
            if y.ndim == 2 and y.shape[-1] in (3, 6):
                return y
            if y.ndim == 1 and y.shape[0] in (3, 6):
                return y
            raise RuntimeError(f"_take_center_from_seq: unexpected ndarray shape={tuple(y.shape)}")

    @torch.no_grad()
    def sample_joint_posterior_at_position(
            model, ds, device, l, t, tau,
            Tmc=1000,
            temp_scale=None,  # 保留接口兼容，但联合t版不再使用
            df=float(getattr(model, "student_df", 6.0)),
            use_denorm=True,
            mc_train_mode=True
    ):
        """
        对固定 (l,t,tau) 做 MC 后验采样（联合 Student-t 版）
        返回:
          samples: [Tmc, 3]   (physical units if use_denorm=True)
          true_y:  [3] or None
          meta:    dict
        """

        df_use = float(getattr(model, "student_df", df))
        gi = _find_global_idx_for_llt(ds, l, t, tau)
        if gi is None:
            raise RuntimeError(f"[JOINT] cannot find sample for (l={l}, t={t}, tau={tau})")

        item = ds[gi]
        if isinstance(item, (tuple, list)):
            if len(item) == 4:
                X, y, y_bl, meta = item
            elif len(item) == 3:
                X, y, meta = item
                y_bl = None
            else:
                raise RuntimeError(f"[JOINT] unexpected ds[gi] item len={len(item)}")
        else:
            raise RuntimeError("[JOINT] ds[gi] must return tuple/list")

        x = X.unsqueeze(0).to(device, non_blocking=True)

        prev_train = model.training
        model.train() if mc_train_mode else model.eval()

        def _denorm_seq_torch(z: torch.Tensor) -> torch.Tensor:
            Y_mean = torch.as_tensor(ds.Y_mean, device=z.device, dtype=z.dtype).view(*([1] * (z.dim() - 1)), -1)
            Y_std = torch.as_tensor(ds.Y_std, device=z.device, dtype=z.dtype).view(*([1] * (z.dim() - 1)), -1)
            return z * Y_std + Y_mean

        def _denorm_np(y_np: np.ndarray) -> np.ndarray:
            y_np = np.asarray(y_np, dtype=np.float32).reshape(-1)
            Y_mean = np.asarray(ds.Y_mean, dtype=np.float32).reshape(-1)
            Y_std = np.asarray(ds.Y_std, dtype=np.float32).reshape(-1)
            return y_np * Y_std[:y_np.shape[0]] + Y_mean[:y_np.shape[0]]

        def _looks_normalized(y_np: np.ndarray) -> bool:
            y_np = np.asarray(y_np, dtype=np.float32).reshape(-1)
            if y_np.size < 3:
                return False
            vp_like, vs_like, rh_like = float(y_np[0]), float(y_np[1]), float(y_np[2])
            return (abs(vp_like) < 20 and abs(vs_like) < 20 and abs(rh_like) < 20)

        samples_list = []

        for _ in range(int(Tmc)):
            out = model(x, return_kl=True)
            if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                raise RuntimeError(
                    "[JOINT] Expected model output like (mu_attr, chol_params, d_rec, kl), "
                    f"but got type={type(out)} len={len(out) if isinstance(out, (tuple, list)) else 'NA'}"
                )

            extra = None
            if isinstance(out, (tuple, list)):
                if len(out) >= 5:
                    mu_attr, chol_params, d_rec, kl, extra = out[:5]
                elif len(out) >= 4:
                    mu_attr, chol_params, d_rec, kl = out[:4]
                else:
                    raise RuntimeError(f"Unexpected model output len={len(out)}")
            else:
                raise RuntimeError("Model output must be tuple/list")

            if mu_attr.dim() != 3 or mu_attr.size(-1) < 3:
                raise RuntimeError(f"[JOINT] mu_attr must be (1,win,3), got {tuple(mu_attr.shape)}")
            if chol_params.dim() != 3 or chol_params.size(-1) != 6:
                raise RuntimeError(f"[JOINT] chol_params must be (1,win,6), got {tuple(chol_params.shape)}")

            L_attr = build_scale_tril_3x3(chol_params)  # [1,win,3,3]

            t0 = int(mu_attr.shape[1] // 2)
            mu0 = mu_attr[:, t0, :]      # [1,3]
            L0 = L_attr[:, t0, :, :]     # [1,3,3]

            samp = sample_multivariate_student_t(
                mu=mu0,
                scale_tril=L0,
                nu=df_use,
                n_samples=1
            )  # [1,1,3]

            samp = samp.squeeze(0).squeeze(0)  # [3]

            if use_denorm:
                samp = _denorm_seq_torch(samp)

            samples_list.append(samp.detach().float().cpu().numpy().reshape(3))

        samples = np.stack(samples_list, axis=0).astype(np.float32)

        model.train(prev_train)

        true_y = None
        try:
            if y is not None:
                y_np = y.detach().float().cpu().numpy() if torch.is_tensor(y) else np.asarray(y, dtype=np.float32)
                y_np = np.asarray(y_np, dtype=np.float32)

                if y_np.ndim == 2 and y_np.shape[1] >= 3:
                    t0 = int(y_np.shape[0] // 2)
                    y0 = y_np[t0, :3].astype(np.float32).reshape(3)

                    if use_denorm and _looks_normalized(y0):
                        true_y = _denorm_np(y0).astype(np.float32).reshape(3)
                    else:
                        true_y = y0
                else:
                    y_np = y_np.reshape(-1)
                    if y_np.shape[0] >= 3:
                        y0 = y_np[:3].astype(np.float32).reshape(3)
                        if use_denorm and _looks_normalized(y0):
                            true_y = _denorm_np(y0).astype(np.float32).reshape(3)
                        else:
                            true_y = y0
        except Exception:
            true_y = None

        return samples, true_y, {"global_idx": gi, "l": int(l), "t": int(t), "tau": int(tau)}

    @torch.no_grad()
    def collect_global_joint_cloud(
            model,
            loader,
            device,
            max_points=50000,
            use_denorm=True,
            mode="mean",  # "mean" / "sample"
            df=float(getattr(model, "student_df", 6.0)),
            mc_train_mode=False,
            sample_max_scale=None,
            sample_max_mahalanobis_scale=None,
    ):
        """
        从 loader 收集全区域三参数点云：
          mode="mean"   -> 收集每个样本中心点的 posterior mean
          mode="sample" -> 收集每个样本中心点的 1 个联合 Student-t 样本

        返回:
          cloud: (N,3)
          true_cloud: (N,3) or None
        """
        df_use = float(getattr(model, "student_df", df))

        prev_train = model.training
        model.train() if mc_train_mode else model.eval()

        pts = []
        true_pts = []

        if not hasattr(loader.dataset, "dataset"):
            ds0 = loader.dataset
        else:
            ds0 = loader.dataset.dataset

        def _denorm_t(z: torch.Tensor):
            if not use_denorm:
                return z
            Y_mean = torch.as_tensor(ds0.Y_mean, device=z.device, dtype=z.dtype).view(*([1] * (z.dim() - 1)), -1)
            Y_std = torch.as_tensor(ds0.Y_std, device=z.device, dtype=z.dtype).view(*([1] * (z.dim() - 1)), -1)
            return z * Y_std + Y_mean

        collected = 0

        for batch in loader:
            if len(batch) == 4:
                X, y, y_bl, metas = batch
            elif len(batch) == 3:
                X, y, metas = batch
            else:
                raise RuntimeError(f"[GLOBAL-JOINT] unexpected batch len={len(batch)}")

            X = X.to(device, non_blocking=(device.type == "cuda"))

            out = model(X, return_kl=True)
            if not (isinstance(out, (tuple, list)) and len(out) >= 4):
                raise RuntimeError("[GLOBAL-JOINT] Expected model output like (mu_attr, chol_params, d_rec, kl)")

            extra = None
            if isinstance(out, (tuple, list)):
                if len(out) >= 5:
                    mu_attr, chol_params, d_rec, kl, extra = out[:5]
                elif len(out) >= 4:
                    mu_attr, chol_params, d_rec, kl = out[:4]
                else:
                    raise RuntimeError(f"Unexpected model output len={len(out)}")
            else:
                raise RuntimeError("Model output must be tuple/list")

            mu_c = _take_center_from_seq(mu_attr)  # (B,3)
            chol_c = _take_center_from_seq(chol_params)  # (B,6)

            if mode == "mean":
                z = mu_c
            elif mode == "sample":
                chol_c_seq = chol_c.unsqueeze(1)  # (B,1,6)
                L_c = build_scale_tril_3x3(chol_c_seq).squeeze(1)  # (B,3,3)
                samp = sample_multivariate_student_t(
                    mu=mu_c,
                    scale_tril=L_c,
                    nu=df_use,
                    n_samples=1,
                    max_scale=(None if sample_max_scale is None else float(sample_max_scale)),
                    max_mahalanobis_scale=(None if sample_max_mahalanobis_scale is None else float(sample_max_mahalanobis_scale)),
                )  # (1,B,3)
                z = samp.squeeze(0)  # (B,3)
            else:
                raise ValueError(f"[GLOBAL-JOINT] unknown mode={mode}")

            z = _denorm_t(z)
            pts.append(z.detach().cpu().numpy())

            if y is not None:
                y_c = _take_center_from_seq(y)
                if torch.is_tensor(y_c):
                    y_c = _denorm_t(y_c)
                    true_pts.append(y_c.detach().cpu().numpy())

            collected += int(z.shape[0])
            if collected >= int(max_points):
                break

        if prev_train:
            model.train()
        else:
            model.eval()

        if len(pts) == 0:
            raise RuntimeError("[GLOBAL-JOINT] no points collected")

        cloud = np.concatenate(pts, axis=0).astype(np.float32)
        if cloud.shape[0] > int(max_points):
            cloud = cloud[:int(max_points)]

        true_cloud = None
        if len(true_pts) > 0:
            true_cloud = np.concatenate(true_pts, axis=0).astype(np.float32)
            if true_cloud.shape[0] > int(max_points):
                true_cloud = true_cloud[:int(max_points)]

        return cloud, true_cloud

    def _posterior_stats(samples):
        import numpy as np
        samples = np.asarray(samples, dtype=np.float64)
        mu = samples.mean(axis=0)
        std = samples.std(axis=0, ddof=1)
        cov = np.cov(samples.T)
        corr = np.corrcoef(samples.T)
        return mu, std, cov, corr

    def _save_posterior_stats_txt(samples, out_txt, true_y=None):
        import numpy as np
        mu, std, cov, corr = _posterior_stats(samples)

        with open(out_txt, "w", encoding="utf-8") as f:
            f.write("Posterior mean:\n")
            f.write(f"VP   = {mu[0]:.6f}\n")
            f.write(f"VS   = {mu[1]:.6f}\n")
            f.write(f"RHOB = {mu[2]:.6f}\n\n")

            f.write("Posterior std:\n")
            f.write(f"VP   = {std[0]:.6f}\n")
            f.write(f"VS   = {std[1]:.6f}\n")
            f.write(f"RHOB = {std[2]:.6f}\n\n")

            if true_y is not None and len(true_y) == 3:
                true_y = np.asarray(true_y, dtype=np.float64).reshape(3)
                f.write("True value:\n")
                f.write(f"VP   = {true_y[0]:.6f}\n")
                f.write(f"VS   = {true_y[1]:.6f}\n")
                f.write(f"RHOB = {true_y[2]:.6f}\n\n")

            f.write("Covariance matrix:\n")
            f.write(np.array2string(cov, precision=6, suppress_small=False))
            f.write("\n\nCorrelation matrix:\n")
            f.write(np.array2string(corr, precision=6, suppress_small=False))

    def plot_joint_3d_scatter(samples, out_png, true_y=None, title="Joint Posterior Samples"):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        vp = samples[:, 0]
        vs = samples[:, 1]
        rh = samples[:, 2]

        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(vp, vs, rh, s=6, alpha=0.22)

        if true_y is not None and len(true_y) == 3:
            ax.scatter(
                [true_y[0]], [true_y[1]], [true_y[2]],
                s=90, marker="*", color="red", label="True"
            )
            ax.legend(loc="best", fontsize=9)

        ax.set_xlabel(r"$V_p$")
        ax.set_ylabel(r"$V_s$")
        ax.set_zlabel(r"$\rho$")
        ax.set_title(title)

        plt.tight_layout()
        plt.savefig(out_png, dpi=220)
        plt.close()
        print("[SAVE]", out_png)

    def plot_joint_3d_kde(samples, out_png, true_y=None, title="3D Joint Density (KDE)"):
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.stats import gaussian_kde
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        vp = samples[:, 0]
        vs = samples[:, 1]
        rh = samples[:, 2]

        xyz = np.vstack([vp, vs, rh])
        kde = gaussian_kde(xyz)
        density = kde(xyz)

        order = np.argsort(density)
        vp, vs, rh, density = vp[order], vs[order], rh[order], density[order]

        fig = plt.figure(figsize=(8.8, 6.6))
        ax = fig.add_subplot(111, projection='3d')

        # 去掉右侧 colorbar 后，主图可以放大一些
        ax.set_position([0.08, 0.08, 0.84, 0.84])

        # 仍然按 density 上色，但不再显示色标
        ax.scatter(vp, vs, rh, c=density, s=8, alpha=0.35)

        if true_y is not None and len(true_y) == 3:
            ax.scatter(
                [true_y[0]], [true_y[1]], [true_y[2]],
                s=95, marker="*", color="red", label="True"
            )
            ax.legend(loc="best", fontsize=9)

        # 改成 LaTeX 标签
        ax.set_xlabel(r"$V_p$", labelpad=10)
        ax.set_ylabel(r"$V_s$", labelpad=10)

        # z 轴标签仍然用 text2D，避免 3D 的 zlabel 被裁掉
        ax.set_zlabel("")
        ax.text2D(
            1.02, 0.53, r"$\rho$",
            transform=fig.transFigure,
            rotation=90, va="center", ha="center", fontsize=10
        )

        ax.set_title(title, pad=14)

        plt.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.22)
        plt.close()
        print("[SAVE]", out_png)

    def plot_joint_corner(samples, out_png, true_y=None, title="Corner Plot"):
        import matplotlib.pyplot as plt
        try:
            import corner
        except Exception as e:
            print("[JOINT][WARN] corner import failed:", repr(e))
            return

        fig = corner.corner(
            samples,
            labels=[r"$V_p$",r"$V_s$",r"$\rho$"],
            show_titles=True,  # 如果你连 VP=... / VS=... / RHOB=... 这些也不想要，就改成 False
            title_fmt=".3f",
            bins=40,
            smooth=1.0,
            truths=true_y if (true_y is not None and len(true_y) == 3) else None,
            truth_color="red"
        )

        # 去掉全局标题，避免和上排子图标题挤在一起
        # fig.suptitle(title, y=0.98, fontsize=12)

        # 给顶部稍微留一点点空间，但不要再加总标题
        fig.subplots_adjust(top=0.97)

        fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        print("[SAVE]", out_png)

    def plot_posterior_cov_heatmap(samples, out_png, title="Posterior Covariance"):
        import numpy as np
        import matplotlib.pyplot as plt

        _, _, cov, _ = _posterior_stats(samples)
        labels = [r"$V_p$",r"$V_s$",r"$\rho$"]

        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        im = ax.imshow(cov, aspect="auto")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("covariance")

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_title(title)

        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cov[i, j]:.3e}", ha="center", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("[SAVE]", out_png)

    def plot_posterior_corr_heatmap(samples, out_png, title="Posterior Correlation"):
        import numpy as np
        import matplotlib.pyplot as plt

        _, _, _, corr = _posterior_stats(samples)
        labels = [r"$V_p$",r"$V_s$",r"$\rho$"]

        fig, ax = plt.subplots(figsize=(5.8, 4.8))
        im = ax.imshow(corr, vmin=-1.0, vmax=1.0, aspect="auto")
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("correlation")

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_title(title)

        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{corr[i, j]:.3f}", ha="center", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("[SAVE]", out_png)

    def plot_posterior_uncertainty_bar(samples, out_png, title="Posterior Uncertainty"):
        import numpy as np
        import matplotlib.pyplot as plt

        mu, std, _, _ = _posterior_stats(samples)
        labels = [r"$V_p$",r"$V_s$",r"$\rho$"]
        x = np.arange(3)

        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        ax.bar(x, mu, yerr=std, capsize=5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("value")
        ax.set_title(title)

        for i in range(3):
            ax.text(i, mu[i], f"{mu[i]:.3f}\n±{std[i]:.3f}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        plt.savefig(out_png, dpi=220, bbox_inches="tight")
        plt.close()
        print("[SAVE]", out_png)

    def export_joint_posterior_plots_for_lt(
            model, ds, device, l, t, out_dir,
            tag="VAL",
            tau=None,
            Tmc=1000,
            temp_scale=None,
            df=float(getattr(model, "student_df", 6.0)),
            mc_train_mode=True
    ):
        """
        对固定井位置 (l,t)，选一个 tau，导出联合后验分析图：
          A) 3D scatter
          B) 3D KDE
          C) corner plot
          D) covariance heatmap
          E) correlation heatmap
          F) uncertainty bar
          G) stats txt / npy
        """
        import os
        import numpy as np

        os.makedirs(out_dir, exist_ok=True)

        if tau is None:
            tau = _pick_tau_for_lt(ds, l, t, prefer_tau=getattr(args, "joint_tau", None))
        if tau is None:
            print(f"[JOINT][WARN] no tau found for (l={l}, t={t})")
            return

        print(f"[JOINT] export posterior plots at (l={l}, t={t}, tau={tau}), tag={tag}, Tmc={Tmc}")

        try:
            samples, true_y, meta = sample_joint_posterior_at_position(
                model, ds, device,
                l=l, t=t, tau=tau,
                Tmc=Tmc,
                temp_scale=temp_scale,
                df=df,
                use_denorm=True,
                mc_train_mode=mc_train_mode
            )
        except Exception as e:
            print(f"[JOINT][WARN] sampling failed at (l={l}, t={t}, tau={tau}):", repr(e))
            return

        base = os.path.join(out_dir, f"jointPosterior_{tag}_l{int(l)}_t{int(t)}_tau{int(tau)}")

        try:
            np.save(base + "_samples.npy", samples)
            if true_y is not None:
                np.save(base + "_true.npy", np.asarray(true_y, dtype=np.float32))
        except Exception as e:
            print("[JOINT][WARN] save npy failed:", repr(e))

        try:
            _save_posterior_stats_txt(samples, base + "_stats.txt", true_y=true_y)
        except Exception as e:
            print("[JOINT][WARN] save stats txt failed:", repr(e))

        plot_joint_3d_scatter(
            samples,
            out_png=base + "_3Dscatter.png",
            true_y=true_y,
            title=f"Joint Posterior Samples ({tag})"
        )

        try:
            plot_joint_3d_kde(
                samples,
                out_png=base + "_3DKDE.png",
                true_y=true_y,
                title=f"3D Joint Density ({tag})"
            )
        except Exception as e:
            print(f"[JOINT][WARN] 3D KDE failed at (l={l}, t={t}, tau={tau}):", repr(e))

        plot_joint_corner(
            samples,
            out_png=base + "_corner.png",
            true_y=true_y,
            title=f"Corner Plot ({tag})"
        )

        try:
            plot_posterior_cov_heatmap(
                samples,
                out_png=base + "_cov.png",
                title=f"Posterior Covariance ({tag})"
            )
        except Exception as e:
            print("[JOINT][WARN] covariance heatmap failed:", repr(e))

        try:
            plot_posterior_corr_heatmap(
                samples,
                out_png=base + "_corr.png",
                title=f"Posterior Correlation ({tag})"
            )
        except Exception as e:
            print("[JOINT][WARN] correlation heatmap failed:", repr(e))

        try:
            plot_posterior_uncertainty_bar(
                samples,
                out_png=base + "_uncertainty.png",
                title=f"Posterior Uncertainty ({tag})"
            )
        except Exception as e:
            print("[JOINT][WARN] uncertainty bar failed:", repr(e))

    def export_global_joint_density_plots(
            model,
            loader,
            device,
            out_dir,
            tag="GLOBAL",
            max_points=50000,
            mode="mean",  # "mean" / "sample"
            df=float(getattr(model, "student_df", 6.0)),
            mc_train_mode=False,
            sample_max_scale=None,
            sample_max_mahalanobis_scale=None,
    ):
        """
        导出全区域三参数联合图：
          A) 3D scatter
          B) 3D KDE
          C) corner
          D) covariance heatmap
          E) correlation heatmap
          F) uncertainty bar
          G) stats txt / npy
        """
        import os
        import numpy as np

        os.makedirs(out_dir, exist_ok=True)

        cloud, true_cloud = collect_global_joint_cloud(
            model=model,
            loader=loader,
            device=device,
            max_points=max_points,
            use_denorm=True,
            mode=mode,
            df=df,
            mc_train_mode=mc_train_mode,
            sample_max_scale=sample_max_scale,
            sample_max_mahalanobis_scale=sample_max_mahalanobis_scale,
        )

        base = os.path.join(out_dir, f"jointGlobal_{tag}_{mode}_N{int(cloud.shape[0])}")

        np.save(base + "_samples.npy", cloud)
        if true_cloud is not None:
            np.save(base + "_true_samples.npy", true_cloud)

        _save_posterior_stats_txt(cloud, base + "_stats.txt", true_y=None)

        plot_joint_3d_scatter(
            cloud,
            out_png=base + "_3Dscatter.png",
            true_y=None,
            title=f"Global Joint Cloud ({tag}, {mode})"
        )

        try:
            plot_joint_3d_kde(
                cloud,
                out_png=base + "_3DKDE.png",
                true_y=None,
                title=f"Global 3D Joint Density ({tag}, {mode})"
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] 3D KDE failed:", repr(e))

        try:
            plot_joint_corner(
                cloud,
                out_png=base + "_corner.png",
                true_y=None,
                title=f"Global Corner Plot ({tag}, {mode})"
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] corner failed:", repr(e))

        try:
            plot_posterior_cov_heatmap(
                cloud,
                out_png=base + "_cov.png",
                title=f"Global Covariance ({tag}, {mode})"
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] covariance failed:", repr(e))

        try:
            plot_posterior_corr_heatmap(
                cloud,
                out_png=base + "_corr.png",
                title=f"Global Correlation ({tag}, {mode})"
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] correlation failed:", repr(e))

        try:
            plot_posterior_uncertainty_bar(
                cloud,
                out_png=base + "_uncertainty.png",
                title=f"Global Uncertainty ({tag}, {mode})"
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] uncertainty failed:", repr(e))

        print(f"[GLOBAL-JOINT] saved global joint plots -> {base}_*.png")



    def export_fig10_for_trace(model, ds_all, device, t0: int, out_dir: str, temp_scale=None, tag="VAL"):
        """
        对固定 trace=t0 输出 Fig10 全套：
          - TRUE raw  (手动连续 line window，避免错位/拼接缝)
          - TRUE band-limited(mod_bl) (同窗)
          - muOnly    (nearest + blinear)
          - predDist  (nearest + blinear)
        """
        import os
        import numpy as np

        dt = float(getattr(args, "dt", 0.001))
        Tmc_2d = int(getattr(args, "Tmc_2d", 80))
        batch_2d = int(getattr(args, "batch_2d", 128))
        t0 = int(t0)

        # [PAPER-OUTPUT] The original manuscript Fig10 covers the entire
        # Marmousi2 section. True, P5/P50/P95, and residual MUST use exactly
        # the same coordinates. Determine their grid from sec_mu below.
        tmin_ms = None
        tmax_ms = None
        LINE_START_ABS = 0  # prediction uses zero-based line indices

        # ==========================================================
        # 1) muOnly（先算出来，用它的 tau_list 对齐 TRUE 的纵轴）
        # ==========================================================
        sec_mu = predict_section_percentiles_fullgrid_for_trace(
            model, ds_all, device, t0=t0,
            Tmc=Tmc_2d, batch_size=batch_2d,
            use_denorm=True, temp_scale=temp_scale,
            mc_train_mode=True, mode="mu", df=float(getattr(model, "student_df", 6.0))
        )
        _chk_sec(sec_mu, f"{tag}-muOnly")
        l_list_idx_true = np.asarray(sec_mu["l_list"], dtype=np.int32)
        if l_list_idx_true.size < 2:
            raise RuntimeError("[PAPER-OUTPUT] Fig10 has fewer than two valid lines")
        print(f"[PAPER-OUTPUT] Fig10 unified grid: lines={len(l_list_idx_true)}, "
              f"time_samples={len(sec_mu['tau_list'])}, t0={t0}", flush=True)

        def _save_fig10_residual(sec_in, label, pred_key="p50"):
            """Save Fig10 residual data on the same l_list/tau_list grid."""
            try:
                res_npz = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_{label}_residual.npz")
                res_sec, res_metrics = build_residual_section_like_prediction(
                    sec_in,
                    ds_all,
                    t0=int(t0),
                    pred_key=pred_key,
                    use_bl=False,
                    residual_sign="pred_minus_true",
                    save_npz=res_npz,
                )
                print(f"[FIG10-RES][{tag}][{label}] metrics =", res_metrics, flush=True)

                fn_res = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_{label}_residual.png")
                ok_res = plot_residual_section_fig9_marmousi_3x1(
                    res_sec,
                    fn_res,
                    dt=dt,
                    x0=float(getattr(args, "fig_x0", 11300.0)),
                    dx=float(getattr(args, "fig_dx", 10.0)),
                    prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
                    prop_units=("m/s", "m/s", "g/cc"),
                    fontsize=13,
                    interpolation="bilinear",
                    tmin_ms=tmin_ms,
                    tmax_ms=tmax_ms,
                    cmap="seismic",
                    dpi=300,
                    qabs=98.0,
                )
                print(f"[FIG10-RES][{tag}][{label}] ok =", ok_res, flush=True)
                _chk_file(fn_res)
            except Exception as e_res:
                import traceback
                print(f"[FIG10-RES][{tag}][{label}][WARN] failed:", repr(e_res), flush=True)
                traceback.print_exc()

        # ==========================================================
        # 2) TRUE raw / TRUE BL：用手动连续 l_list_idx_true + 预测的 tau_list
        # ==========================================================
        try:
            fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_true.png")
            plot_true_props_section_for_trace(
                ds_all, t0=t0, out_png=fn, dt=dt,
                l_list=l_list_idx_true,  # ✅ 连续线窗（idx）
                tau_list=sec_mu["tau_list"],  # ✅ 纵轴与预测对齐
                interpolation="nearest",
                use_bl=False,
                line_start_abs=LINE_START_ABS,
                tmin_ms=tmin_ms, tmax_ms=tmax_ms
            )
            _chk_file(fn)
        except Exception as e:
            print(f"[FIG10][{tag}][WARN] TRUE(raw) failed:", repr(e))

        try:
            fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_trueBL.png")
            plot_true_props_section_for_trace(
                ds_all, t0=t0, out_png=fn, dt=dt,
                l_list=l_list_idx_true,
                tau_list=sec_mu["tau_list"],
                interpolation="nearest",
                use_bl=True,
                line_start_abs=LINE_START_ABS,
                tmin_ms=tmin_ms, tmax_ms=tmax_ms
            )
            _chk_file(fn)
        except Exception as e:
            print(f"[FIG10][{tag}][WARN] TRUE(mod_bl) failed:", repr(e))


        # ---------- muOnly plots ----------
        fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_muOnly_nearest.png")
        plot_section_percentiles_3x3(sec_mu, fn, dt=dt, interpolation="nearest", title_suffix="")
        _chk_file(fn)

        fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_muOnly_blinear.png")
        plot_section_percentiles_3x3(sec_mu, fn, dt=dt, interpolation="bilinear", title_suffix="")
        _chk_file(fn)
        # ---------- muOnly 的 P50，按 Fig9 排版再输出一张 ----------
        try:
            fn = os.path.join(out_dir, f"fig9_{tag}_trace_t{t0:03d}_P50_from_muOnly.png")
            export_p50_as_fig9_layout(
                sec_mu,
                fn,
                dt=dt,
                prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
                prop_units=("m/s", "m/s", "g/cc"),
                fontsize=11,
                interpolation="bilinear",
                tmin_ms=None,  # 使用完整时间范围，和 Fig10 对齐
                tmax_ms=None,
                use_index_x=False,
            )
            _chk_file(fn)
        except Exception as e:
            print(f"[FIG9-P50][{tag}][WARN] muOnly P50 export failed:", repr(e))

        # ---------- muOnly 残差数据保存：P50 - true ----------
        _save_fig10_residual(sec_mu, label="muOnly_P50", pred_key="p50")

        # ---------- muOnly (FUSED) ----------
        try:
            sec_mu_f = fuse_section_percentiles(
                sec_mu,
                fuse_radius_tau=int(getattr(args, "fuse_tau", 2)),
                fuse_sigma_tau=float(getattr(args, "fuse_sigma_tau", 1.0)),
                fuse_radius_line=int(getattr(args, "fuse_line", 1)),
                fuse_sigma_line=float(getattr(args, "fuse_sigma_line", 1.0)),
            )
            _chk_sec(sec_mu_f, f"{tag}-muOnly-FUSED")

            fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_muOnly_fused_nearest.png")
            plot_section_percentiles_3x3(sec_mu_f, fn, dt=dt, interpolation="nearest", title_suffix="(fused-nearest)")
            _chk_file(fn)

            fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_muOnly_fused_blinear.png")
            plot_section_percentiles_3x3(sec_mu_f, fn, dt=dt, interpolation="bilinear", title_suffix="(fused-blinear)")
            _chk_file(fn)
        except Exception as e:
            print(f"[FIG10][{tag}][WARN] muOnly fuse failed:", repr(e))

        # ---------- predDist ----------
        sec_pred = predict_section_percentiles_fullgrid_for_trace(
            model, ds_all, device, t0=t0,
            Tmc=Tmc_2d, batch_size=batch_2d,
            use_denorm=True, temp_scale=temp_scale,
            mc_train_mode=True, mode="pred", df=float(getattr(model, "student_df", 6.0))
        )
        _chk_sec(sec_pred, f"{tag}-predDist")

        fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_predDist_nearest.png")
        plot_section_percentiles_3x3(sec_pred, fn, dt=dt, interpolation="nearest", title_suffix="")
        _chk_file(fn)

        fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_predDist_blinear.png")
        plot_section_percentiles_3x3(sec_pred, fn, dt=dt, interpolation="bilinear", title_suffix="")
        _chk_file(fn)
        # ---------- predDist 的 P50，按 Fig9 排版再输出一张 ----------
        try:
            fn = os.path.join(out_dir, f"fig9_{tag}_trace_t{t0:03d}_P50_from_predDist.png")
            export_p50_as_fig9_layout(
                sec_pred,
                fn,
                dt=dt,
                prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
                prop_units=("m/s", "m/s", "g/cc"),
                fontsize=11,
                interpolation="bilinear",
                tmin_ms=None,  # 使用完整时间范围，和 Fig10 对齐
                tmax_ms=None,
                use_index_x=False,
            )
            _chk_file(fn)
        except Exception as e:
            print(f"[FIG9-P50][{tag}][WARN] predDist P50 export failed:", repr(e))

        # ---------- predDist 残差数据保存：P50 - true ----------
        _save_fig10_residual(sec_pred, label="predDist_P50", pred_key="p50")

        # ---------- predDist (FUSED) ----------
        try:
            sec_pred_f = fuse_section_percentiles(
                sec_pred,
                fuse_radius_tau=int(getattr(args, "fuse_tau", 2)),
                fuse_sigma_tau=float(getattr(args, "fuse_sigma_tau", 1.0)),
                fuse_radius_line=int(getattr(args, "fuse_line", 1)),
                fuse_sigma_line=float(getattr(args, "fuse_sigma_line", 1.0)),
            )
            _chk_sec(sec_pred_f, f"{tag}-predDist-FUSED")

            fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_predDist_fused_nearest.png")
            plot_section_percentiles_3x3(sec_pred_f, fn, dt=dt, interpolation="nearest", title_suffix="(fused-nearest)")
            _chk_file(fn)

            fn = os.path.join(out_dir, f"fig10_{tag}_trace_t{t0:03d}_predDist_fused_blinear.png")
            plot_section_percentiles_3x3(sec_pred_f, fn, dt=dt, interpolation="bilinear",
                                         title_suffix="(fused-blinear)")
            _chk_file(fn)
        except Exception as e:
            print(f"[FIG10][{tag}][WARN] predDist fuse failed:", repr(e))
    # ==========================================================
    # 0) gather metas
    # ==========================================================
    metas_all = []
    for batch in val_loader:
        metas_all.extend(list(batch[-1]))  # metas=(l,t,tau,is_well)

    # 1) truth (phys)
    val_trues = _gather_val_truth_denorm(val_loader, ds_all)

    # ✅ 中心点兼容：如果真值是 (N,win,3)，取中心时间点 -> (N,3)
    val_trues = np.asarray(val_trues)
    if val_trues.ndim == 3 and val_trues.shape[-1] == 3:
        t0 = val_trues.shape[1] // 2
        val_trues = val_trues[:, t0, :]
    elif val_trues.ndim != 2 or val_trues.shape[1] != 3:
        raise RuntimeError(f"[run_eval_and_plots] unexpected val_trues shape: {val_trues.shape}")

    # ---------- 2) 验证集预测：mean + std_pred + scale（标准化空间） ----------
    mean_n, std_pred_n, scale_n = mc_predict_loader(
        model, val_loader, device,
        T=50, temp_scale=temp_scale,
        df=float(getattr(model, "student_df", 6.0)),
        return_scale=True,
        dropout_only=True
    )

    mean_n = np.asarray(mean_n)
    std_pred_n = np.asarray(std_pred_n)
    scale_n = np.asarray(scale_n)

    if mean_n.ndim != 2 or mean_n.shape[1] != 3:
        raise RuntimeError(f"[run_eval_and_plots] mean_n shape must be (N,3), got {mean_n.shape}")
    if std_pred_n.shape != mean_n.shape:
        raise RuntimeError(f"[run_eval_and_plots] std_pred_n shape mismatch: {std_pred_n.shape} vs {mean_n.shape}")
    if scale_n.shape != mean_n.shape:
        raise RuntimeError(f"[run_eval_and_plots] scale_n shape mismatch: {scale_n.shape} vs {mean_n.shape}")
    if val_trues.shape != mean_n.shape:
        raise RuntimeError(f"[run_eval_and_plots] val_trues shape mismatch: {val_trues.shape} vs {mean_n.shape}")

    if len(metas_all) != mean_n.shape[0]:
        print(f"[WARN] metas({len(metas_all)}) != preds({mean_n.shape[0]}). "
              f"请确保 val_loader shuffle=False，且 mc_predict_loader 与这里遍历顺序一致。")

    # ---- 反归一化到物理空间 ----
    mean_d = mean_n * ds_all.Y_std[None, :] + ds_all.Y_mean[None, :]
    std_pred_d = std_pred_n * ds_all.Y_std[None, :]   # 预测分布总 std（epi + t-ale）
    scale_d = scale_n * ds_all.Y_std[None, :]         # Student-t 的 scale σ

    # ---------- 2.1) 反推 epistemic std（物理空间） ----------
    df = float(getattr(model, "student_df", 6.0))
    t_var_factor = df / (df - 2.0)
    var_epi_d = np.maximum(std_pred_d ** 2 - (scale_d ** 2) * t_var_factor, 0.0)
    std_epi_d = np.sqrt(var_epi_d)

    # Held-out PW3 may evaluate intervals, but must not determine their width.
    # Keep the raw model distribution; calibrate only with separate training-well folds.

    # ---------- 3) 指标 + 图（用 mean_d 和 std_pred_d） ----------
    compute_metrics_and_save(val_trues, mean_d, out_dir, tag="val")

    # ==========================================================
    # ✅ Dual reliability / Dual ECE（Gaussian vs Student-t）
    # ==========================================================
    def reliability_curve_dual(
            y_true_d, mu_d, std_pred_d, scale_d, df=float(getattr(model, "student_df", 6.0)),
            conf_levels=(0.5, 0.68, 0.8, 0.9, 0.95),
            out_dir=".", tag="val"
    ):
        """
        两条覆盖曲线：
          - Gaussian: mu ± z*std_pred
          - Student-t(近似): mu ± t_ppf * sigma_total
            sigma_total := sqrt( std_epi^2 + scale^2 )   （把 epistemic 当高斯叠加）
        """
        import os, numpy as np, matplotlib.pyplot as plt
        from scipy.stats import norm, t as student_t

        os.makedirs(out_dir, exist_ok=True)
        alphas = np.array(conf_levels, dtype=np.float64)

        # --- 反推 epistemic ---
        t_var_factor = df / (df - 2.0)
        var_epi = np.maximum(std_pred_d ** 2 - (scale_d ** 2) * t_var_factor, 0.0)
        std_epi = np.sqrt(var_epi)
        sigma_total = np.sqrt(std_epi ** 2 + scale_d ** 2)  # 近似

        # --- Gaussian coverage ---
        z = norm.ppf((1.0 + alphas) / 2.0)[:, None, None]
        inside_g = ((y_true_d[None, :, :] >= mu_d[None, :, :] - z * std_pred_d[None, :, :]) &
                    (y_true_d[None, :, :] <= mu_d[None, :, :] + z * std_pred_d[None, :, :])).mean(axis=1)  # (K,3)

        # --- Student-t coverage (approx) ---
        tq = student_t.ppf((1.0 + alphas) / 2.0, df=df)[:, None, None]
        inside_t = ((y_true_d[None, :, :] >= mu_d[None, :, :] - tq * sigma_total[None, :, :]) &
                    (y_true_d[None, :, :] <= mu_d[None, :, :] + tq * sigma_total[None, :, :])).mean(axis=1)  # (K,3)

        # plot
        plt.figure(figsize=(6.2, 4.6))
        names = [r"$V_p$",r"$V_s$",r"$\rho$"]
        for i, nm in enumerate(names):
            plt.plot(alphas, inside_g[:, i], marker="o", label=f"{nm}-Gaussian")
            plt.plot(alphas, inside_t[:, i], marker="s", linestyle="--", label=f"{nm}-Student-t")

        plt.plot(alphas, alphas, "k:", label="Ideal")
        plt.xlabel("Nominal confidence")
        plt.ylabel("Empirical coverage")
        plt.ylim(0, 1.0)
        plt.grid(alpha=0.3)
        plt.legend(ncol=2, fontsize=9)
        fn = os.path.join(out_dir, f"reliability_curve_dual_{tag}.png")
        plt.tight_layout()
        plt.savefig(fn, dpi=220)
        plt.close()
        print("[SAVE]", fn)

        return inside_g, inside_t, alphas

    def expected_calibration_error_credible_dual(
            y_true_d, mu_d, std_pred_d, scale_d, df=float(getattr(model, "student_df", 6.0)),
            conf_levels=(0.5, 0.68, 0.8, 0.9, 0.95)
    ):
        """
        dual ECE：
          - ECE_G: 用 Gaussian(mu,std_pred)
          - ECE_T: 用 Student-t(approx)(mu, sigma_total)
        返回 per-channel: ece_g[3], ece_t[3]
        """
        import numpy as np
        from scipy.stats import norm, t as student_t

        alphas = np.array(conf_levels, dtype=np.float64)

        t_var_factor = df / (df - 2.0)
        var_epi = np.maximum(std_pred_d ** 2 - (scale_d ** 2) * t_var_factor, 0.0)
        std_epi = np.sqrt(var_epi)
        sigma_total = np.sqrt(std_epi ** 2 + scale_d ** 2)

        ece_g = []
        ece_t = []
        for i in range(3):
            errs_g = []
            errs_t = []
            for a in alphas:
                z = norm.ppf((1.0 + a) / 2.0)
                inside_g = ((y_true_d[:, i] >= mu_d[:, i] - z * std_pred_d[:, i]) &
                            (y_true_d[:, i] <= mu_d[:, i] + z * std_pred_d[:, i])).mean()
                errs_g.append(abs(inside_g - a))

                tq = student_t.ppf((1.0 + a) / 2.0, df=df)
                inside_t = ((y_true_d[:, i] >= mu_d[:, i] - tq * sigma_total[:, i]) &
                            (y_true_d[:, i] <= mu_d[:, i] + tq * sigma_total[:, i])).mean()
                errs_t.append(abs(inside_t - a))

            ece_g.append(float(np.mean(errs_g)))
            ece_t.append(float(np.mean(errs_t)))

        return ece_g, ece_t

    try:
        inside_g, inside_t, alphas = reliability_curve_dual(
            y_true_d=val_trues, mu_d=mean_d,
            std_pred_d=std_pred_d, scale_d=scale_d,
            df=float(getattr(model, "student_df", 6.0)),
            conf_levels=(0.5, 0.68, 0.8, 0.9, 0.95),
            out_dir=out_dir, tag="val"
        )
        ece_g, ece_t = expected_calibration_error_credible_dual(
            y_true_d=val_trues, mu_d=mean_d,
            std_pred_d=std_pred_d, scale_d=scale_d,
            df=float(getattr(model, "student_df", 6.0)),
            conf_levels=(0.5, 0.68, 0.8, 0.9, 0.95),
        )
        print("[ECE][dual] Gaussian per-channel =", [f"{e:.3f}" for e in ece_g])
        print("[ECE][dual] Student-t per-channel =", [f"{e:.3f}" for e in ece_t])

    except Exception as e:
        print("[WARN] dual reliability/ECE failed:", repr(e))

    # ==========================================================
    # 你原来的补充图：这里 std 用 std_pred_d 更合理
    # ==========================================================
    try:
        plot_parity_and_residuals(val_trues, mean_d, out_dir, tag="val")
        well_flags_plot = _gather_val_flags(val_loader)
        plot_well_nonwell_box(
            y_true=val_trues, y_pred=mean_d,
            well_flags=well_flags_plot, out_dir=out_dir, tag="val"
        )
        plot_global_means_tripanel(val_trues, mean_d, std_pred_d, out_dir, tag="val")
        plot_uncertainty_hist(std_pred_d.reshape(-1, 3), out_dir, tag="val", q_clip=99.0, logx=False)
    except Exception as e:
        print("[WARN] 生成补充图时出错：", repr(e))

    # ==========================================================
    # ✅ Robust pick: prefer val_indices (stable), fallback to metas_all
    #   - 支持 prefer_lt / prefer_t
    #   - 返回 val_well_lts(去重稳定排序) + val_lt(最终选中的验证井)
    # ==========================================================
    def _pick_val_well_lt(ds_all, metas_all, val_indices=None, prefer_lt=None, prefer_t=None):
        import numpy as np

        val_well_lts = []

        # ---- 1) from val_indices ----
        if (val_indices is not None) and hasattr(ds_all, "samples") and hasattr(ds_all, "is_well_sample"):
            vi = np.asarray(val_indices, dtype=np.int64).reshape(-1)
            vi = vi[(vi >= 0) & (vi < len(ds_all))]
            if vi.size > 0:
                mask = np.asarray(ds_all.is_well_sample, dtype=bool)[vi]
                if mask.any():
                    lt = np.asarray(ds_all.samples, dtype=int)[vi[mask], :2]
                    val_well_lts = [(int(l), int(t)) for (l, t) in lt]

        # ---- 2) fallback: from metas_all ----
        if len(val_well_lts) == 0:
            for m in metas_all:
                if isinstance(m, (list, tuple)) and len(m) >= 4 and bool(m[3]):
                    val_well_lts.append((int(m[0]), int(m[1])))

        # ---- dedup + stable sort ----
        val_well_lts = sorted(set(val_well_lts), key=lambda x: (x[1], x[0]))
        if len(val_well_lts) == 0:
            return [], None

        # ---- prefer exact (l,t) ----
        if prefer_lt is not None:
            prefer_lt = (int(prefer_lt[0]), int(prefer_lt[1]))
            if prefer_lt in val_well_lts:
                return val_well_lts, prefer_lt

        # ---- prefer trace t ----
        if prefer_t is not None:
            prefer_t = int(prefer_t)
            cand = [lt for lt in val_well_lts if int(lt[1]) == prefer_t]
            if len(cand) > 0:
                cand = sorted(cand, key=lambda x: x[0])
                return val_well_lts, cand[0]

        # default
        return val_well_lts, val_well_lts[0]

    # ==========================================================
    # ✅ 选验证井 / 验证伪井
    #    Marmousi2 synthetic 没有真实井时，优先使用 args._pseudo_val_lt。
    #    不再强制旧工区的 (142,219) 或 t=219。
    # ==========================================================
    preferred_val_lt = getattr(args, "_pseudo_val_lt", None)
    val_well_lts, val_lt = _pick_val_well_lt(
        ds_all, metas_all,
        val_indices=val_indices,
        prefer_lt=preferred_val_lt
    )

    if (val_lt is None) or (len(val_well_lts) == 0):
        print("[2D][FATAL] 没有验证井/验证伪井样本(is_well=True)。将跳过 Fig10/Fig9/Profile。")
        return

    t0_val = int(val_lt[1])
    l0_val = int(val_lt[0])
    print(f"[VAL] using val_lt=(l={l0_val}, t={t0_val}); candidates={val_well_lts[:10]}", flush=True)
    # ==========================================================
    # ✅ Vertical resolution check：用验证井 (l0_val, t0_val)
    # ==========================================================
    try:
        well_vertical_resolution_check(
            model, ds_all, device,
            l0_val, t0_val, out_dir,
            Tmc=50,
            fdom=args.dominant_freq,
            dt=args.dt,
            tag="res_check_final",
            temp_scale=temp_scale,
        )

    except Exception as e:
        print("[RES-CHECK][VAL][WARN] well_vertical_resolution_check failed:", repr(e), flush=True)

    # ==========================================================
    # ✅ Fig10: 只准备对齐信息，暂时不执行
    #   原因：Fig10 full-grid MC 最耗时，放到最后，避免阻塞 Profile/Fig9/Joint
    # ==========================================================
    fig10_align_ready = False
    fig10_align_tidx = None
    fig10_align_trace_abs = None
    pending_rand_fig10_t = None

    marmousi_mode = (int(ds_all.T) == 1)

    if marmousi_mode:
        TRACE_ABS_ALIGN = 0
        TIDX_ALIGN = 0
        print(
            "[FIG10][ALIGN-PREP] Marmousi2 mode detected: ds_all.T=1, force TIDX_ALIGN=0.",
            flush=True
        )
    else:
        TRACE_START_ABS = 1650
        TRACE_ABS_ALIGN = 1869
        TIDX_ALIGN = int(TRACE_ABS_ALIGN - TRACE_START_ABS)

        if not (0 <= TIDX_ALIGN < ds_all.T):
            print(
                f"[FIG10][ALIGN-PREP][INFO] TIDX_ALIGN={TIDX_ALIGN} out of range [0,{ds_all.T - 1}], "
                f"fallback to validation t={int(t0_val)}.",
                flush=True
            )
            TIDX_ALIGN = int(t0_val)
            TRACE_ABS_ALIGN = int(TIDX_ALIGN)

    if not (0 <= int(TIDX_ALIGN) < int(ds_all.T)):
        print(
            f"[FIG10][ALIGN-PREP][WARN] final TIDX_ALIGN={TIDX_ALIGN} out of range [0,{ds_all.T - 1}], "
            "will skip Fig10 ALIGN.",
            flush=True
        )
    else:
        fig10_align_ready = True
        fig10_align_tidx = int(TIDX_ALIGN)
        fig10_align_trace_abs = int(TRACE_ABS_ALIGN)
        print(
            f"[FIG10][ALIGN-PREP] prepared t_idx={fig10_align_tidx} "
            f"(trace_abs={fig10_align_trace_abs}); Fig10 will be exported LAST.",
            flush=True
        )

    # ==========================================================
    # ✅ 5) plot well profiles：验证井 + 随机训练井
    # ==========================================================
    def _plot_all_for_one_well(l, t, prefix):
        l = int(l)
        t = int(t)

        if not (0 <= l < int(ds_all.L)):
            print(f"[PROFILE][WARN] l={l} out of range [0,{ds_all.L - 1}], skip {prefix}.", flush=True)
            return

        if not (0 <= t < int(ds_all.T)):
            print(f"[PROFILE][WARN] t={t} out of range [0,{ds_all.T - 1}], skip {prefix}.", flush=True)
            return

        print(f"[PROFILE] plot {prefix} at (l={l}, t={t})", flush=True)

        try:
            plot_profile_at(
                model, ds_all, device,
                l=l, t=t, out_dir=out_dir,
                tag=f"{prefix}_profile",
                Tmc=30,
                fdom=getattr(args, "dominant_freq", 45.0),
                dt=getattr(args, "dt", 0.001),
                temp_scale=temp_scale,
                space="depth"
            )
        except Exception as e:
            print(f"[WARN] plot_profile_at failed at (l={l}, t={t}): {repr(e)}", flush=True)

        try:
            plot_well_physical_with_bandlimit(
                model, ds_all, device,
                l=l, t=t, out_dir=out_dir,
                tag=f"{prefix}_well_phys",
                Tmc=30,
                fdom=getattr(args, "dominant_freq", 45.0),
                temp_scale=temp_scale
            )
        except Exception as e:
            print(f"[WARN] plot_well_physical_with_bandlimit failed at (l={l}, t={t}): {repr(e)}", flush=True)

        try:
            plot_profile_01(
                model, ds_all, device,
                l=l, t=t, out_dir=out_dir,
                Tmc=30,
                tag=f"{prefix}_profile01",
                temp_scale=temp_scale
            )
        except Exception as e:
            print(f"[WARN] plot_profile_01 failed at (l={l}, t={t}): {repr(e)}", flush=True)

    # ✅ 验证井：不要再用 val_well_lts[0] 覆盖 val_lt
    _plot_all_for_one_well(l0_val, t0_val, prefix="val_only_well")

    # ==========================================================
    # ✅ Joint posterior plots for validation well
    # ==========================================================
    df_use = float(getattr(model, "student_df", getattr(args, "student_df", 6.0)))

    try:
        export_joint_posterior_plots_for_lt(
            model, ds_all, device,
            l=int(l0_val), t=int(t0_val),
            out_dir=out_dir,
            tag="VALWELL",
            tau=getattr(args, "joint_tau", None),
            Tmc=int(getattr(args, "joint_tmc", 1000)),
            df=df_use,
            mc_train_mode=True
        )
    except Exception as e:
        print("[JOINT][VAL][WARN] export failed:", repr(e), flush=True)

    if cont_loader is not None:
        try:
            export_global_joint_density_plots(
                model=model,
                loader=cont_loader,
                device=device,
                out_dir=out_dir,
                tag="CONT_GLOBAL",
                max_points=int(getattr(args, "joint_global_n", 50000)),
                mode="mean",
                df=df_use,
                mc_train_mode=False
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] export failed:", repr(e), flush=True)

    if cont_loader is not None:
        try:
            export_global_joint_density_plots(
                model=model,
                loader=cont_loader,
                device=device,
                out_dir=out_dir,
                tag="CONT_GLOBAL",
                max_points=int(getattr(args, "joint_global_n", 50000)),
                mode="sample",
                df=df_use,
                mc_train_mode=False,
                sample_max_scale=None,
                sample_max_mahalanobis_scale=None,
            )
        except Exception as e:
            print("[GLOBAL-JOINT][WARN] export(sample) failed:", repr(e), flush=True)

    # ==========================================================
    # ✅ random other well：从训练井中选一口，不再使用旧工区 t=215 排除逻辑
    # ==========================================================
    import numpy as np
    rng = np.random.default_rng(getattr(args, "seed", 0))

    if not hasattr(ds_all, "samples"):
        print("[RAND][WARN] ds_all.samples 不存在，无法从 indices 推 (l,t)。将跳过随机井。", flush=True)
    else:
        if train_indices is not None:
            cand_idx = np.asarray(train_indices, dtype=np.int64)
        else:
            cand_idx = np.arange(len(ds_all), dtype=np.int64)

        is_well_full = np.asarray(ds_all.is_well_sample).astype(bool)
        cand_idx = cand_idx[(cand_idx >= 0) & (cand_idx < len(is_well_full))]
        cand_idx = cand_idx[is_well_full[cand_idx]]

        other_lts = []
        for idx in cand_idx:
            l, t, tau = ds_all.samples[int(idx)]
            lt = (int(l), int(t))

            # 只排除验证井本身，不再排除 t=215
            if lt != (int(l0_val), int(t0_val)):
                other_lts.append(lt)

        other_lts = sorted(set(other_lts))

        if len(other_lts) == 0:
            print("[RAND][WARN] 找不到不同于验证井的“其他井 (l,t)”。将不画随机井。", flush=True)
        else:
            lt_rand = other_lts[int(rng.integers(0, len(other_lts)))]
            l0_rand = int(lt_rand[0])
            t0_rand = int(lt_rand[1])

            print(f"[RAND] selected other well = (l={l0_rand}, t={t0_rand})", flush=True)

            # Marmousi2 中 T=1，随机井的 t 通常也是 0；
            # 此时 Fig10 是同一张 trace section，不重复导出，避免覆盖/冗余。
            if 0 <= t0_rand < int(ds_all.T):
                if fig10_align_ready and int(t0_rand) == int(fig10_align_tidx):
                    print(
                        f"[FIG10][RAND-PREP] skip duplicate Fig10 because t_rand={t0_rand} "
                        f"is same as ALIGN t={fig10_align_tidx}.",
                        flush=True
                    )
                else:
                    pending_rand_fig10_t = int(t0_rand)
                    print(
                        f"[FIG10][RAND-PREP] prepared RAND Fig10 at t={pending_rand_fig10_t}; "
                        "will be exported LAST.",
                        flush=True
                    )
            else:
                print(
                    f"[FIG10][RAND-PREP][WARN] t0_rand={t0_rand} out of range [0,{ds_all.T - 1}], skip RAND Fig10.",
                    flush=True
                )

            _plot_all_for_one_well(l0_rand, t0_rand, prefix="rand_other_well")

        # ==========================================================
        # ✅ Fig.9（改成整幅裁剪区预测图，不再只画井附近窗口）
        #   - 对 wellhood / pseudo-well 情况更合适
        #   - 对整个 crop 画预测均值
        #   - 风格接近 marmousi2_crop_preview.png
        # ==========================================================
        try:
            import numpy as np
            import os

            # ------------------------------------------------------
            # 1) Marmousi synthetic 这里通常 T=1，所以固定 trace index = 0
            # ------------------------------------------------------
            t_fixed = 0
            if not (0 <= t_fixed < ds_all.T):
                raise RuntimeError(
                    f"[FIG9-FULL] t_fixed={t_fixed} out of range [0,{ds_all.T - 1}]"
                )

            # ------------------------------------------------------
            # 2) 整个 line 范围：不再只取 29 条线窗口
            # ------------------------------------------------------
            l_list_full_idx = list(range(int(ds_all.L)))

            # ------------------------------------------------------
            # 3) 整个 tau 范围：取该 trace 下的全部 tau
            # ------------------------------------------------------
            samples0 = np.asarray(ds_all.samples, dtype=int)
            m_t = (samples0[:, 1] == int(t_fixed))
            if int(np.sum(m_t)) == 0:
                raise RuntimeError(
                    f"[FIG9-FULL] no samples for dataset trace t_fixed={t_fixed}"
                )

            tau_list_full = np.unique(samples0[m_t, 2]).astype(int)
            tau_list_full.sort()

            print("\n========== FIG9 FULLCROP DEBUG INFO ==========")
            print("t_fixed =", t_fixed)
            print("L =", ds_all.L, " | Nt(full) =", len(tau_list_full))
            print("l range =", l_list_full_idx[0], "->", l_list_full_idx[-1])
            print("tau range =", tau_list_full[0], "->", tau_list_full[-1])
            print("==============================================\n")

            # ------------------------------------------------------
            # 4) 做 full-grid 预测
            #    直接用你当前 Fig9 的 fullgrid 推理函数
            # ------------------------------------------------------
            sec_idx = mc_predict_section_mean_fullgrid(
                model, ds_all, device,
                t_fixed=t_fixed,
                l_list_full=l_list_full_idx,
                tau_list_full=tau_list_full,
                Tmc=30,
                temp_scale=temp_scale,
                batch_size=128,
                collate_fn=_collate,
                mc_train_mode=True,
                ctx_mode="none",
                keep_k=3
            )

            if sec_idx is None:
                print("[FIG9-FULL][WARN] empty section.")
            else:
                sec = dict(sec_idx)

                print("[FIG9-FULL] mean.shape =", np.asarray(sec["mean"]).shape)
                print("[FIG9-FULL] missing =", sec.get("missing", "NA"))

                # --------------------------------------------------
                # 5) 输出整幅预测图（对应你说的“预测第四张图这种”）
                # --------------------------------------------------
                fn = os.path.join(out_dir, "fig9_fullcrop_pred_mean.png")

                plot_section_mean_fig9_fullcrop(
                    sec,
                    fn,
                    dt=getattr(args, "dt", 0.001),
                    prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
                    prop_units=("m/s", "m/s", "g/cc"),
                    fontsize=12,
                    interpolation="bilinear",

                    # Fig9 predicted section 坐标
                    dx=10.0,
                    x0=11300.0,

                    dpi=300,
                )

                _chk_file(fn)

                # --------------------------------------------------
                # 6) 保存残差数据：预测均值 - 真实弹性参数模型
                #    输出 npz/json，并额外保存一张残差剖面图，口径与 full 版本一致
                # --------------------------------------------------
                try:
                    res_npz = os.path.join(out_dir, f"fig9_fullcrop_residual_t{int(t_fixed)}.npz")
                    res_sec, res_metrics = build_residual_section_like_prediction(
                        sec,
                        ds_all,
                        t0=int(t_fixed),
                        pred_key="mean",
                        use_bl=False,
                        residual_sign="pred_minus_true",
                        save_npz=res_npz,
                    )
                    print("[FIG9-FULL-RES] metrics =", res_metrics, flush=True)

                    fn_res = os.path.join(out_dir, f"fig9_fullcrop_residual_t{int(t_fixed)}.png")
                    ok_res = plot_residual_section_fig9_marmousi_3x1(
                        res_sec,
                        fn_res,
                        dt=getattr(args, "dt", 0.001),
                        x0=float(getattr(args, "fig_x0", 11300.0)),
                        dx=float(getattr(args, "fig_dx", 10.0)),
                        prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
                        prop_units=("m/s", "m/s", "g/cc"),
                        fontsize=13,
                        interpolation=getattr(args, "interp", "bilinear"),
                        tmin_ms=getattr(args, "fig_tmin_ms", None),
                        tmax_ms=getattr(args, "fig_tmax_ms", None),
                        cmap="RdBu_r",
                        dpi=300,
                        qabs=98.0,
                    )
                    print("[FIG9-FULL-RES] ok =", ok_res, flush=True)
                    _chk_file(fn_res)
                except Exception as e_res:
                    import traceback
                    print("[FIG9-FULL-RES][WARN] residual section failed:", repr(e_res), flush=True)
                    traceback.print_exc()

        except Exception as e:
            print("[FIG9-FULL][WARN] fullcrop mean section plot failed:", repr(e))
    # ==========================================================
    # ✅ Fig10 LAST：所有 Profile / Fig9 / Joint / Global 图都完成后，再导出 Fig10
    #   这样即使 Fig10 很慢或卡住，前面的论文图也已经保存
    # ==========================================================
    print("\n[FIG10][LAST] START exporting Fig10 after all other plots.", flush=True)

    if fig10_align_ready:
        try:
            print(
                f"[FIG10][LAST][ALIGN] export t_idx={fig10_align_tidx} "
                f"(trace_abs={fig10_align_trace_abs})",
                flush=True
            )
            export_fig10_for_trace(
                model, ds_all, device,
                t0=int(fig10_align_tidx),
                out_dir=out_dir,
                temp_scale=temp_scale,
                tag=f"ALIGN_tidx{int(fig10_align_tidx)}"
            )
            print("[FIG10][LAST][ALIGN] DONE", flush=True)
        except Exception as e:
            import traceback
            print("[FIG10][LAST][ALIGN][WARN] failed:", repr(e), flush=True)
            traceback.print_exc()
    else:
        print("[FIG10][LAST][ALIGN] skipped because fig10_align_ready=False.", flush=True)

    if pending_rand_fig10_t is not None:
        try:
            print(
                f"[FIG10][LAST][RAND] export t_idx={int(pending_rand_fig10_t)}",
                flush=True
            )
            export_fig10_for_trace(
                model, ds_all, device,
                t0=int(pending_rand_fig10_t),
                out_dir=out_dir,
                temp_scale=temp_scale,
                tag=f"RAND_tidx{int(pending_rand_fig10_t)}"
            )
            print("[FIG10][LAST][RAND] DONE", flush=True)
        except Exception as e:
            import traceback
            print("[FIG10][LAST][RAND][WARN] failed:", repr(e), flush=True)
            traceback.print_exc()

    print("[FIG10][LAST] END", flush=True)
    # ==========================================================
    # ✅ final file check
    # ==========================================================
    hits = sorted(glob.glob(os.path.join(out_dir, "*_well*_profile*.*")))
    print("[CHK] *_well*_profile* files:", hits[:10], " ... total=", len(hits))

    import glob, os

    mu_files = sorted(glob.glob(os.path.join(out_dir, "fig10_*_muOnly_*.png")))
    pd_files = sorted(glob.glob(os.path.join(out_dir, "fig10_*_predDist_*.png")))
    fig9_files = sorted(glob.glob(os.path.join(out_dir, "fig9_*png")))

    print("[CHK] 2D section muOnly files:", mu_files[:5], " ... total=", len(mu_files))
    print("[CHK] 2D section predDist files:", pd_files[:5], " ... total=", len(pd_files))
    print("[CHK] Fig9 mean section files:", fig9_files[:5], " ... total=", len(fig9_files))

    # ✅ 也检查输入剖面输出
    inp_hits = sorted(glob.glob(os.path.join(out_dir, "input_stack_t*_seismic.png")))
    seam_hits = sorted(glob.glob(os.path.join(out_dir, "input_stack_t*_seamStrength.png")))
    print("[CHK] input seismic files:", inp_hits[:10], " ... total=", len(inp_hits))
    print("[CHK] seamStrength files:", seam_hits[:10], " ... total=", len(seam_hits))
    fig10_hits = sorted(glob.glob(os.path.join(out_dir, "fig10_*_trace_t*.png")))
    print("[CHK] Fig10 files:", fig10_hits[:10], " ... total=", len(fig10_hits))





def _warmup_weight(ep: int, warmup_epochs: int, final_weight: float, mode: str = "linear") -> float:
    """返回当前 epoch 的 warmup 权重 (线性/余弦)"""
    if warmup_epochs is None or warmup_epochs <= 0:
        return float(final_weight)
    if ep <= warmup_epochs:
        if mode == "cos":
            # 余弦升温，更平滑
            return float(final_weight) * 0.5 * (1.0 - math.cos(math.pi * ep / float(warmup_epochs)))
        # 线性升温
        return float(final_weight) * (ep / float(warmup_epochs))
    return float(final_weight)


def build_residual_section_like_prediction(
    sec,
    ds,
    t0=None,
    pred_key="mean",
    use_bl: bool = False,
    residual_sign: str = "pred_minus_true",
    save_npz: str | None = None,
):
    """
    Build residual section between predicted section and true elastic model.

    Parameters
    ----------
    sec : dict
        Prediction section. It should contain either:
          - sec["mean"] with shape [L, Nt, 3], or
          - sec["p50"] with shape [L, Nt, 3].
        It must contain sec["l_list"] and sec["tau_list"].
    ds : VolumeWindowDataset
        Dataset with ds.mod or ds.mod_bl, whose shape is [L, T, 3, N].
    t0 : int
        Fixed trace index. If None, use sec["t0"].
    pred_key : str
        Prediction array key. For CNN mean section use "mean"; for Fig10 use "p50".
    use_bl : bool
        If True, residual is computed against ds.mod_bl; otherwise against ds.mod.
    residual_sign : str
        "pred_minus_true" or "true_minus_pred".
    save_npz : str | None
        If provided, save pred/true/residual and axes into an npz file.

    Returns
    -------
    res_sec : dict
        {"mean": residual, "pred": pred, "true": true, "l_list":..., "tau_list":..., "t0":...}
    metrics : dict
        Per-channel residual statistics in physical units.
    """
    import os
    import json
    import numpy as np

    if sec is None or not isinstance(sec, dict):
        raise RuntimeError("[RESIDUAL] invalid sec")

    if pred_key in sec:
        pred = np.asarray(sec[pred_key], dtype=np.float32)
    elif "mean" in sec:
        pred = np.asarray(sec["mean"], dtype=np.float32)
    elif "p50" in sec:
        pred = np.asarray(sec["p50"], dtype=np.float32)
    else:
        raise RuntimeError("[RESIDUAL] sec must contain 'mean' or 'p50'")

    if pred.ndim != 3 or pred.shape[-1] < 3:
        raise RuntimeError(f"[RESIDUAL] bad pred shape: {pred.shape}; expect [L,Nt,3]")

    l_list = np.asarray(sec.get("l_list", np.arange(pred.shape[0])), dtype=np.int64).reshape(-1)
    tau_list = np.asarray(sec.get("tau_list", np.arange(pred.shape[1])), dtype=np.int64).reshape(-1)

    if len(l_list) != pred.shape[0] or len(tau_list) != pred.shape[1]:
        raise RuntimeError(
            f"[RESIDUAL] axis length mismatch: pred={pred.shape}, "
            f"len(l_list)={len(l_list)}, len(tau_list)={len(tau_list)}"
        )

    if t0 is None:
        if "t0" not in sec:
            raise RuntimeError("[RESIDUAL] t0 is None and sec has no 't0'")
        t0 = int(sec["t0"])
    else:
        t0 = int(t0)

    MOD = ds.mod_bl if (use_bl and hasattr(ds, "mod_bl") and ds.mod_bl is not None) else ds.mod
    if MOD is None:
        raise RuntimeError("[RESIDUAL] ds.mod is None")

    L_full, T_full, C_full, N_full = MOD.shape
    if not (0 <= t0 < T_full):
        raise RuntimeError(f"[RESIDUAL] t0 out of range: t0={t0}, T={T_full}")
    if C_full < 3:
        raise RuntimeError(f"[RESIDUAL] expect 3 props in MOD, got C={C_full}")

    # l_list here should be dataset line indices. If a plotted distance axis is passed by mistake,
    # this explicit check avoids silently indexing wrong locations.
    if np.nanmedian(l_list.astype(float)) > max(5000, L_full * 2):
        raise RuntimeError(
            "[RESIDUAL] l_list looks like Distance(m), not dataset line index. "
            "Use the original section from prediction, before converting x-axis to distance."
        )

    l_idx = l_list[(l_list >= 0) & (l_list < L_full)]
    tau_idx = tau_list[(tau_list >= 0) & (tau_list < N_full)]
    if len(l_idx) != len(l_list) or len(tau_idx) != len(tau_list):
        raise RuntimeError(
            f"[RESIDUAL] clipped axes changed length: l {len(l_list)}->{len(l_idx)}, "
            f"tau {len(tau_list)}->{len(tau_idx)}"
        )

    true_sec = MOD[l_idx, t0, :, :]              # [L, 3, N]
    true_sec = true_sec[:, :, tau_idx]           # [L, 3, Nt]
    true_sec = np.transpose(true_sec, (0, 2, 1)).astype(np.float32)  # [L, Nt, 3]

    pred3 = pred[:, :, :3].astype(np.float32)
    if true_sec.shape != pred3.shape:
        raise RuntimeError(f"[RESIDUAL] pred/true shape mismatch: pred={pred3.shape}, true={true_sec.shape}")

    if residual_sign == "pred_minus_true":
        residual = pred3 - true_sec
    elif residual_sign == "true_minus_pred":
        residual = true_sec - pred3
    else:
        raise ValueError("residual_sign must be 'pred_minus_true' or 'true_minus_pred'")

    labs = ["VP", "VS", "RHOB"]
    metrics = {"sign": residual_sign, "per_channel": {}}
    for i, lab in enumerate(labs):
        r = residual[:, :, i]
        r = r[np.isfinite(r)]
        if r.size == 0:
            metrics["per_channel"][lab] = {"MAE": None, "RMSE": None, "Mean": None, "Std": None, "P95Abs": None}
        else:
            metrics["per_channel"][lab] = {
                "MAE": float(np.mean(np.abs(r))),
                "RMSE": float(np.sqrt(np.mean(r ** 2))),
                "Mean": float(np.mean(r)),
                "Std": float(np.std(r)),
                "P95Abs": float(np.percentile(np.abs(r), 95)),
            }

    res_sec = {
        "t0": int(t0),
        "l_list": l_list.tolist(),
        "tau_list": tau_list.tolist(),
        "mean": residual.astype(np.float32),
        "pred": pred3.astype(np.float32),
        "true": true_sec.astype(np.float32),
        "residual_sign": residual_sign,
        "metrics": metrics,
    }

    if save_npz is not None:
        out_dir = os.path.dirname(os.path.abspath(str(save_npz)))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(
            save_npz,
            residual=res_sec["mean"],
            pred=res_sec["pred"],
            true=res_sec["true"],
            l_list=np.asarray(l_list),
            tau_list=np.asarray(tau_list),
            t0=np.asarray([int(t0)], dtype=np.int32),
        )
        json_path = str(save_npz).replace(".npz", "_metrics.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"[SAVE] {save_npz}", flush=True)
        print(f"[SAVE] {json_path}", flush=True)

    return res_sec, metrics


def plot_residual_section_fig9_marmousi_3x1(
    res_sec,
    out_png,
    dt=0.001,
    x0=11300.0,
    dx=10.0,
    prop_names=(r"$V_p$", r"$V_s$", r"$\rho$"),
    prop_units=("m/s", "m/s", "g/cc"),
    fontsize=13,
    interpolation="bilinear",
    tmin_ms=None,
    tmax_ms=None,
    cmap="seismic",
    dpi=300,
    qabs=98.0,
):
    """
    Plot signed residual section with the same 3×1 Fig9-style layout.
    res_sec["mean"] should be residual with shape [L, Nt, 3].
    """
    import os
    import numpy as np
    import matplotlib
    try:
        matplotlib.use("Agg", force=True)
    except Exception:
        pass
    import matplotlib.pyplot as plt

    if res_sec is None or (not isinstance(res_sec, dict)) or ("mean" not in res_sec):
        print("[RES-PLOT][WARN] invalid residual section.", flush=True)
        return False

    R = np.asarray(res_sec["mean"], dtype=np.float32)
    l_list = np.asarray(res_sec.get("l_list", np.arange(R.shape[0])), dtype=np.float32)
    tau_list = np.asarray(res_sec.get("tau_list", np.arange(R.shape[1])), dtype=np.float32)

    if R.ndim != 3 or R.shape[2] < 3:
        print(f"[RES-PLOT][WARN] bad residual shape={R.shape}", flush=True)
        return False
    if len(l_list) < 2 or len(tau_list) < 2:
        print("[RES-PLOT][WARN] residual section too small.", flush=True)
        return False

    t_ms_all = tau_list * float(dt) * 1000.0
    keep = np.ones_like(t_ms_all, dtype=bool)
    if tmin_ms is not None:
        keep &= (t_ms_all >= float(tmin_ms))
    if tmax_ms is not None:
        keep &= (t_ms_all <= float(tmax_ms))
    if int(keep.sum()) >= 2:
        R_use = R[:, keep, :]
        t_ms = t_ms_all[keep]
    else:
        R_use = R
        t_ms = t_ms_all

    if np.nanmedian(l_list) > 5000:
        x_vals = l_list
    else:
        x_vals = float(x0) + l_list * float(dx)
    extent = [float(x_vals[0]), float(x_vals[-1]), float(t_ms[-1]), float(t_ms[0])]

    def symmetric_limits(img2d, q=98.0):
        x = img2d[np.isfinite(img2d)]
        if x.size < 10:
            vmax = float(np.nanmax(np.abs(img2d))) if np.isfinite(img2d).any() else 1.0
        else:
            vmax = float(np.nanpercentile(np.abs(x), q))
        if (not np.isfinite(vmax)) or vmax <= 0:
            vmax = 1.0
        return -vmax, vmax

    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize + 3,
        "axes.labelsize": fontsize + 1,
        "xtick.labelsize": fontsize,
        "ytick.labelsize": fontsize,
    })

    out_png = os.path.abspath(str(out_png))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(8.2, 10.2), constrained_layout=True)
    sign_text = res_sec.get("residual_sign", "pred_minus_true")
    title_suffix = "Prediction - True" if sign_text == "pred_minus_true" else "True - Prediction"

    for i, ax in enumerate(axes):
        img = R_use[:, :, i].T
        vmin, vmax = symmetric_limits(img, q=qabs)
        im = ax.imshow(
            img,
            aspect="auto",
            extent=extent,
            origin="upper",
            cmap=cmap,
            interpolation=interpolation,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(f"{prop_names[i]} residual ({title_suffix})", pad=8)
        ax.set_ylabel("Time (ms)")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Distance (m)")
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.018)
        cb.set_label(prop_units[i], rotation=90, labelpad=7)

    fig.savefig(out_png, dpi=int(dpi), bbox_inches="tight")
    plt.close(fig)

    if os.path.exists(out_png):
        print(f"[SAVE] {out_png}", flush=True)
        return True
    print(f"[RES-PLOT][WARN] save failed: {out_png}", flush=True)
    return False

# ====================== Main ======================


def export_manuscript_v1_figure_set(out_dir):
    """Collect the original paper's figure set from the revised results.

    This function is output-only. It does not modify weights, data, model
    predictions, percentile samples, calibration results, or blind-well splits.
    """
    import glob
    import shutil
    from pathlib import Path
    out_dir = Path(out_dir)
    paper_dir = out_dir / "paper_figures_v1_layout"
    paper_dir.mkdir(parents=True, exist_ok=True)
    patterns = [
        "training_curves_with_physics.png",
        "parity_val*.png", "residuals_val*.png",
        "val_only_well_profile_l*_t*_clean.png",
        "res_check_final_ncc_l*_t*.png",
        "jointGlobal_CONT_GLOBAL_sample_N*_3Dscatter.png",
        "jointGlobal_CONT_GLOBAL_sample_N*_3DKDE.png",
        "jointGlobal_CONT_GLOBAL_sample_N*_corner.png",
        "fig10_ALIGN_tidx*_trace_t*_muOnly_blinear.png",
        "fig9_fullcrop_pred_mean.png",
        "fig9_fullcrop_residual_t*.png",
    ]
    copied = []
    for pattern in patterns:
        for fn in sorted(glob.glob(str(out_dir / pattern))):
            source = Path(fn)
            destination = paper_dir / source.name
            shutil.copy2(source, destination)
            copied.append(str(destination))
    print(f"[PAPER-OUTPUT] {len(copied)} figures collected: {paper_dir}", flush=True)
    return copied

def main():
    import argparse
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--mod", required=True)
    ap.add_argument("--angles", nargs="+", type=int, default=[0,1,2])
    ap.add_argument("--props",  nargs="+", type=int, default=[0,1,2])
    ap.add_argument("--win", type=int, default=121)
    ap.add_argument("--tstride", type=int, default=1)
    ap.add_argument("--use_time_position", action="store_true", default=True,
                    help="add normalized absolute time-index channel to CNN; no Mod labels are used")
    ap.add_argument("--no_time_position", action="store_false", dest="use_time_position",
                    help="ablation: disable time-coordinate channel")
    ap.add_argument("--norm_scheme", type=str, default="angle", choices=["angle", "angle_time"],
                    help="default angle-only normalization prevents time-window-dependent seismic scaling")
    ap.add_argument("--warmup_phys", type=int, default=15)
    ap.add_argument("--phys_ramp_len", type=int, default=15)
    ap.add_argument("--well_warm", type=int, default=3)
    ap.add_argument("--well_cool_start", type=int, default=80)
    ap.add_argument("--well_min_ratio", type=float, default=1.0,
                    help="final/baseline well term weight; 1 maintains sparse-well supervision")
    ap.add_argument("--lambda_recon", type=float, default=0.01)
    ap.add_argument("--mode", type=str, default="full", choices=["full","spatial","wellhood"])
    ap.add_argument("--line_stride", type=int, default=1)
    ap.add_argument("--trace_stride", type=int, default=1)
    ap.add_argument("--phase_line", type=int, default=0)
    ap.add_argument("--phase_trace", type=int, default=0)

    ap.add_argument("--wells_xlsx", type=str, default="")
    ap.add_argument("--well_radius", type=int, default=0)
    ap.add_argument("--well_loss_weight", type=float, default=1.0)
    ap.add_argument("--well_channel_weights", type=float, nargs=3, default=[1.0,1.0,3.0],
                    help="relative Vp/Vs/density weights in the existing well MSE; loss form unchanged")
    ap.add_argument("--internal_holdout_line", type=int, default=None,
                    help="hold out one of the four training wells; PW3 stays excluded")
    ap.add_argument("--calibrate_physics_from_training_wells", action="store_true",
                    help="fit initial angle gains and admissible rock bounds using visible training wells only")
    ap.add_argument("--training_only", action="store_true",
                    help="save final checkpoint and return before any external test/plots")
    ap.add_argument("--strict_spatial_guard", action="store_true",
                    help="exclude overlapping input patches, not just the central holdout trace")
    ap.add_argument("--far_keep_ratio", type=float, default=0.0)
    ap.add_argument("--well_min_per_batch", type=int, default=32)
    ap.add_argument("--student_df", type=float, default=6.0)
    ap.add_argument("--cal_weight_samples", type=int, default=16,
                    help="number of Bayesian weight draws for final PW3 calibration")
    ap.add_argument("--cal_t_samples", type=int, default=128,
                    help="Student-t draws per weight sample for final PW3 calibration")
    ap.add_argument("--physics_loss_weight", type=float, default=0.08)
    ap.add_argument("--dominant_freq", type=float, default=35.0)
    ap.add_argument("--physics_phase_deg", type=float, default=0.0,
                    help="constant phase rotation of the inversion wavelet; use nonzero values only for model-mismatch sensitivity tests")
    ap.add_argument("--angle_degs", nargs="+", type=float, default=[5.0, 15.0, 25.0],
                    help="实际部分叠加角度(度)，数量必须与 --angles 一致")
    ap.add_argument("--physics_wavelet_len", type=int, default=81,
                    help="完整 Ricker 卷积核长度；Marmousi2 推荐 81 点并配合 win=121")
    ap.add_argument("--physics_smooth_sigma", type=float, default=3.0,
                    help="弹性参数局部 Gaussian 低通先验的标准差(样点)")
    ap.add_argument("--contrast_eps", type=float, default=0.01)

    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    # ---- LR (兼容老参数) ----
    ap.add_argument("--lr_main", type=float, default=None,
                    help="主网络学习率；若不填则用 --lr")
    ap.add_argument("--lr_phys", type=float, default=None,
                    help="物理核学习率；若不填则取 lr_main 的一半")

    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--beta_kl", type=float, default=5e-5)
    ap.add_argument("--bayes", type=str, default="reparam", choices=["reparam","flipout"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--out", type=str, default="bnn_ckpt_physics")

    # wells 初始参数（供 auto calibrate 搜索中心值）
    ap.add_argument("--wells_line_origin", type=float, default=None,
                    help="Required explicitly when external well-coordinate mapping is used")
    ap.add_argument("--wells_trace_origin", type=float, default=None,
                    help="Required explicitly when external well-coordinate mapping is used")
    ap.add_argument("--wells_line_scale", type=float, default=None,
                    help="Required explicitly when external well-coordinate mapping is used")
    ap.add_argument("--wells_trace_scale", type=float, default=None,
                    help="Required explicitly when external well-coordinate mapping is used")
    ap.add_argument("--wells_line_offset", type=float, default=None,
                    help="Required explicitly when external well-coordinate mapping is used")
    ap.add_argument("--wells_trace_offset", type=float, default=None,
                    help="Required explicitly when external well-coordinate mapping is used")

    ap.add_argument("--phys_K", type=int, default=3)
    ap.add_argument("--phys_fmin", type=float, default=10.0)
    ap.add_argument("--phys_fmax", type=float, default=70.0)
    ap.add_argument("--phys_center_avg", type=int, default=3)
    ap.add_argument("--phys_eps", type=float, default=0.02)
    ap.add_argument("--phys_standardize", action="store_true", default=True)

    ap.add_argument("--loow_names", type=str, default="",
                    help="留井验证：用 Excel 的井名选择，多口以分号分隔，如 'WellA;WellB'")
    ap.add_argument("--loow_rows", type=str, default="",
                    help="留井验证：用 Excel 的行号(1-based)选择，多行以分号分隔，如 '2;7;12'")

    ap.add_argument("--lambda_lat", type=float, default=0.12,
                        help="lateral continuity loss weight (line direction)")
    ap.add_argument("--warm_lat_ep", type=int, default=5,
                        help="start epoch for lateral continuity loss")
    ap.add_argument("--lat_max_gap", type=int, default=12)

    ap.add_argument("--line_block", type=int, default=16)  # ✅ 8 -> 16
    ap.add_argument("--line_quota", type=float, default=0.7)  # ✅ 0.5 -> 0.7

    ap.add_argument("--line_ctx", type=int, default=11, help="2.5D: odd number of neighboring lines")

    ap.add_argument("--use_posenc", action="store_true", default=True)
    ap.add_argument("--pe_dim", type=int, default=16)
    ap.add_argument("--use_multiscale", action="store_true", default=True)
    ap.add_argument("--ms_scales", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--use_dilated", action="store_true", default=True)
    ap.add_argument("--dilations", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--recon", type=str, default="student", choices=["student", "gauss"])
    ap.add_argument("--dt", type=float, default=0.001,
                    help="时间采样间隔(秒)，用于频谱损失/带限卷积，fs=1/dt")
    ap.add_argument(
        "--lambda_vaim",
        type=float,
        default=0.0,  # Marmousi2主实验使用独立LF约束，不额外叠加VAIM辅助项
        help="weight of VAIM band-limited prior loss"
    )
    ap.add_argument("--warm_vaim_ep", type=int, default=0,
                    help="VAIM warmup epochs (keep lambda_vaim=0 before this epoch)")
    ap.add_argument("--vaim_ramp_len", type=int, default=5,
                    help="ramp length epochs to reach args.lambda_vaim")
    ap.add_argument("--n_comp", type=int, default=3)
    ap.add_argument("--covariance_mode", type=str, default="full", choices=["full", "diagonal"],
                    help="full joint 3x3 scale matrix (proposed) or diagonal scale matrix (R1-1 ablation)")
    # ---- 低频先验相关参数（额外约束 A 的低频部分）----
    ap.add_argument("--lf_cut", type=float, default=8.0,
                    help="低频先验截止频率(Hz)，默认 8Hz，可按区域低频趋势调整")
    # 物理带限先验 + 岩石物理先验的权重
    ap.add_argument(
        "--prior_weight", "--lf_weight", dest="prior_weight", type=float, default=0.08,
        help="relative weight of the well-log low-frequency trend loss (LF); set 0 for LF ablation"
    )
    ap.add_argument("--avo_weight", type=float, default=1.0,
                    help="relative weight of AVO data misfit; set 0 for AVO ablation")
    ap.add_argument(
        "--rp_weight", type=float, default=0.02,
        help="weight for rock-physics prior (Vp/Vs range & RHOB floor) in PhysicsInformedLossLearnable"
    )

    ap.add_argument("--num_heads", type=int, default=8)
    ap.add_argument("--num_layers", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.02)
    ap.add_argument("--weight_decay", type=float, default=0.006)
    args = ap.parse_args()
    _validate_well_mapping_args(args)
    if any(not math.isfinite(v) or v <= 0 for v in args.well_channel_weights):
        raise ValueError("well_channel_weights must be finite and positive")
    if args.internal_holdout_line is not None and not args.training_only:
        raise ValueError("Internal selection requires --training_only; external reports are disabled")
    if not args.wells_xlsx and args.mode != "full":
        raise ValueError("Strict 4-well Marmousi2 blind test requires --mode full (unlabeled seismic permitted).")
    if not args.wells_xlsx and (args.well_radius != 0 or args.far_keep_ratio != 0):
        raise ValueError("Marmousi2 four-well supervision requires --well_radius 0 --far_keep_ratio 0.")
    if args.win <= args.physics_wavelet_len - 1:
        raise ValueError("win must exceed full convolution wavelet support")
    print(f"[R3-PROTOCOL] positional channel={args.use_time_position}, "
          f"normalization={args.norm_scheme}, well={args.well_loss_weight}, "
          f"physics={args.physics_loss_weight}, LF={args.prior_weight}, lateral={args.lambda_lat}")
    global COVARIANCE_MODE
    COVARIANCE_MODE = str(args.covariance_mode).lower()
    if COVARIANCE_MODE not in ("full", "diagonal"):
        raise ValueError(f"Unsupported covariance_mode={COVARIANCE_MODE}")
    # 兼容老参：如果没传 lr_main / lr_phys，就从 lr 推导
    if getattr(args, "lr_main", None) is None:
        args.lr_main = args.lr  # 用老的 --lr
    if getattr(args, "lr_phys", None) is None:
        args.lr_phys = max(1e-6, float(args.lr_main) * 0.5)

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    stack4d, key_s = load_4d(args.stack)
    mod4d,   key_m = load_4d(args.mod)

    # 快速体检（含 RHOB）
    quick_stats("Stack(angle0)", stack4d[:,:,0,:])
    quick_stats("Stack(angle1)", stack4d[:,:,1,:])
    quick_stats("Stack(angle2)", stack4d[:,:,2,:])
    # Do not inspect full-volume Mod statistics before the PW3 blind test.
    print(f"[INPUT] Mod shape={tuple(mod4d.shape)}; full-volume label statistics deferred until final test.", flush=True)

    os.makedirs(args.out, exist_ok=True)

    # ---------- A) 读取井表 + 自动标定 +（可选）按井名/行号选择 LOOW（直接替换整段） ----------
    wells = None
    loow_pairs_vol = []  # [(l_idx, t_idx), ...] 体坐标（用于留井验证：可扩展为“井邻域”而非单点）

    def _expand_area_pairs(core_pairs, L, T, R):
        """把 LOOW 井中心点扩展成 (l,t) 邻域集合（去重+clip）"""
        R = int(max(0, R))
        out = set()
        for (l0, t0) in core_pairs:
            l0, t0 = int(l0), int(t0)
            for l in range(l0 - R, l0 + R + 1):
                if not (0 <= l < L):
                    continue
                for t in range(t0 - R, t0 + R + 1):
                    if 0 <= t < T:
                        out.add((int(l), int(t)))
        return sorted(list(out))

    if getattr(args, "wells_xlsx", None):
        # 1) 读工程线/道，做自动标定，得到用于训练/采样的 wells（体坐标）
        wells_raw_all = load_wells_xlsx(args.wells_xlsx, base=1, swap_lt=True)
        L, T = int(stack4d.shape[0]), int(stack4d.shape[1])

        wells, best_params = auto_calibrate_wells(
            wells_raw_all, L, T,
            line_origin=args.wells_line_origin, trace_origin=args.wells_trace_origin,
            line_scale=args.wells_line_scale, trace_scale=args.wells_trace_scale,
            line_offset=args.wells_line_offset, trace_offset=args.wells_trace_offset,
            out_dir=args.out, verbose=True
        )
        print("[AUTO-WELLS] Using calibrated params:", best_params)

        # 2) （可选）从 Excel 第一列“井名”筛选留井；或用行号筛选
        try:
            import pandas as pd
            df = pd.read_excel(args.wells_xlsx, header=None, engine="openpyxl")
        except Exception:
            import pandas as pd
            df = pd.read_excel(args.wells_xlsx, header=None)

        # 约定：第一列=井名，第二列=线号(工程坐标)，第三列=道号(工程坐标)
        df = df.iloc[:, :3].copy()
        df.columns = ["name", "line_eng", "trace_eng"]

        pick_df = None
        loow_names = getattr(args, "loow_names", None)
        loow_rows  = getattr(args, "loow_rows", None)

        if loow_names:
            want = [x.strip() for x in str(loow_names).split(";") if x.strip()]
            pick_df = df[df["name"].astype(str).isin(want)].copy()
            if len(pick_df) == 0:
                print(f"[LOOW][WARN] 井名未匹配到：{want}")

        elif loow_rows:
            try:
                rows = [int(x) for x in str(loow_rows).split(";") if str(x).strip()]
            except Exception:
                rows = []
            rows_1based_in = [r for r in rows if 1 <= r <= len(df)]
            if len(rows_1based_in) < len(rows):
                print("[LOOW][WARN] 有行号越界，已忽略。")
            if rows_1based_in:
                pick_df = df.iloc[[r - 1 for r in rows_1based_in]].copy()

        # 3) 把选中的 LOOW 井（工程线/道）用“最佳参数”映射到体索引
        if pick_df is not None and len(pick_df) > 0:
            wells_raw_loow = pick_df[["line_eng", "trace_eng"]].to_numpy()

            # 注意：训练 wells_raw_all 用 swap_lt=True 读进来（可能发生过交换）
            # LOOW 这里列是 (line_eng, trace_eng)，需要与 best_params 的 swap 逻辑一致：
            swap_for_loow = not bool(best_params.get("swap", False))

            loow_vol = map_wells_to_volume(
                wells_raw_loow, L, T,
                swap=swap_for_loow,
                one_based=bool(best_params.get("one_based", True)),
                line_origin=best_params.get("line_origin", args.wells_line_origin),
                trace_origin=best_params.get("trace_origin", args.wells_trace_origin),
                line_scale=best_params.get("line_scale", args.wells_line_scale),
                trace_scale=best_params.get("trace_scale", args.wells_trace_scale),
                line_offset=best_params.get("line_offset", args.wells_line_offset),
                trace_offset=best_params.get("trace_offset", args.wells_trace_offset),
                round_mode=best_params.get("round_mode", "round"),
                clip=True, verbose=True
            )

            loow_core = [(int(l), int(t)) for (l, t) in loow_vol]
            for nm, (le, te), (lv, tv) in zip(
                    pick_df["name"].to_numpy(),
                    wells_raw_loow,
                    loow_core):
                print(f"[DEBUG] LOOW {nm}: eng(line,trace)=({le},{te}) -> vol(l,t)=({lv},{tv})")

            # ✅ 建议：LOOW 留“井邻域”而不是只留中心点，防止空间泄露
            holdout_R = int(getattr(args, "loow_holdout_radius", args.well_radius))
            loow_pairs_vol = _expand_area_pairs(loow_core, L, T, holdout_R)

            print(f"[LOOW] chosen core wells -> volume indices: {loow_core}")
            print(f"[LOOW] holdout AREA size={len(loow_pairs_vol)} (R={holdout_R})")

        else:
            if loow_names or loow_rows:
                print("[LOOW][WARN] 未从 Excel 选到 LOOW 井；将采用常规分层验证。")

    # ==========================================================
    # ✅ Marmousi2 synthetic：没有真实井表时自动创建 5 个伪井
    #    - Well1 / Well2 / Well4 / Well5 参与训练
    #    - Well3 作为 LOOW 验证井
    #    注意：Marmousi2 转换后的 T 通常为 1，因此 t_idx 固定为 0。
    # ==========================================================
    if (wells is None) or (len(wells) == 0):
        L, T = int(stack4d.shape[0]), int(stack4d.shape[1])
        if str(args.mode) != "full":
            print("[MARMousi2][WARN] For sparse-label + unlabeled-seismic training, --mode full is recommended.", flush=True)

        # 选择 5 个横向位置，避开边界，并覆盖左、中、右区域
        # 对 L=560，大致对应 line = 89, 179, 280, 380, 470
        pseudo_line_fracs = [0.16, 0.32, 0.50, 0.68, 0.84]

        pseudo_wells = np.array([
            [
                int(round(frac * (L - 1))),
                0 if T == 1 else int(round(0.50 * (T - 1)))
            ]
            for frac in pseudo_line_fracs
        ], dtype=np.int32)

        # clip 防止极端尺寸越界
        pseudo_wells[:, 0] = np.clip(pseudo_wells[:, 0], 0, L - 1)
        pseudo_wells[:, 1] = np.clip(pseudo_wells[:, 1], 0, T - 1)

        # 5 个都标记为 well；
        # split 时 Well3 被放入验证集，Well1/Well2/Well4/Well5 留在训练集
        wells = pseudo_wells

        pseudo_train_core = [
            (int(pseudo_wells[0, 0]), int(pseudo_wells[0, 1])),  # Well1
            (int(pseudo_wells[1, 0]), int(pseudo_wells[1, 1])),  # Well2
            (int(pseudo_wells[3, 0]), int(pseudo_wells[3, 1])),  # Well4
            (int(pseudo_wells[4, 0]), int(pseudo_wells[4, 1])),  # Well5
        ]

        pseudo_val_core = [
            (int(pseudo_wells[2, 0]), int(pseudo_wells[2, 1]))   # Well3
        ]

        # Inner folds contain only the original four training wells. PW3 must
        # remain absent from labels, scaling, LF processing and model selection.
        reserved_pw3 = tuple(pseudo_val_core[0])
        if args.internal_holdout_line is not None:
            chosen = (int(args.internal_holdout_line), int(reserved_pw3[1]))
            if chosen not in pseudo_train_core:
                raise ValueError("internal_holdout_line must be one of the four training well lines")
            wells = np.asarray(pseudo_train_core,dtype=np.int32)
            pseudo_train_core = [lt for lt in pseudo_train_core if lt != chosen]
            pseudo_val_core = [chosen]
        args._expected_train_wells = len(pseudo_train_core)

        # A radius line_ctx-1 prevents any training/test patch overlap.
        holdout_R = max(
            int(getattr(args, "well_radius", 0)),
            int(getattr(args, "line_ctx", 1)) // 2 + 1
        )
        if args.strict_spatial_guard:
            holdout_R = max(holdout_R,int(args.line_ctx)-1)
        excluded_cores = list(set(pseudo_val_core+[reserved_pw3]))
        loow_pairs_vol = _expand_area_pairs(excluded_cores, L, T, holdout_R)
        args._pseudo_holdout_lt_set = set((int(l), int(t)) for l, t in loow_pairs_vol)

        # 传给最终绘图函数，优先选择这个验证伪井
        args._pseudo_val_lt = pseudo_val_core[0]

        print(
            f"[PSEUDO-WELL] No wells_xlsx provided. Use 5 pseudo wells: "
            f"{[(int(l), int(t)) for l, t in pseudo_wells]}"
        )
        print(f"[PSEUDO-WELL] train pseudo wells = {pseudo_train_core}")
        print(f"[PSEUDO-WELL] val pseudo well    = {pseudo_val_core[0]}")
        print(f"[PSEUDO-WELL] LOOW holdout area size={len(loow_pairs_vol)} (R={holdout_R})")

    # ==========================================================
    # ✅ Helper: 2.5D 邻线泄漏防护（正确带宽：±hl）
    # ==========================================================
    def apply_25d_guard(ds, train_indices, val_indices):
        """
        2.5D 防泄漏：剔除 train 中会在输入 patch 里“看到” val 的样本
        条件：同 trace(t) 且 |l_train - l_val| <= hl
        """
        train_indices = np.asarray(train_indices, dtype=np.int64)
        val_indices = np.asarray(val_indices, dtype=np.int64)

        hl = int(getattr(ds, "line_ctx", 1)) // 2
        if hl <= 0 or train_indices.size == 0 or val_indices.size == 0:
            return train_indices

        samples = np.asarray(ds.samples).astype(int)
        L = int(getattr(ds, "L", getattr(ds, "stack", samples) .shape[0] if hasattr(ds, "stack") else samples[:, 0].max() + 1))

        lt_val = samples[val_indices, :2].astype(int)
        val_lt_set = set((int(l), int(t)) for (l, t) in lt_val)

        forbid_lt_set = set()
        for (lv, tv) in val_lt_set:
            lv = int(lv); tv = int(tv)
            for l2 in range(lv - hl, lv + hl + 1):
                if 0 <= l2 < L:
                    forbid_lt_set.add((int(l2), int(tv)))

        lt_train = samples[train_indices, :2].astype(int)
        keep = np.array([(int(l), int(t)) not in forbid_lt_set for (l, t) in lt_train], dtype=bool)

        removed = int((~keep).sum())
        if removed > 0:
            print(f"[SPLIT][25D-GUARD] removed {removed} train samples (hl={hl}) to avoid 2.5D neighbor leakage.")
        return train_indices[keep]

    # ==========================================================
    # ✅ Helper: 强自检（同 (l,t) + 2.5D 邻线）
    # ==========================================================
    def check_no_leak(ds, train_indices, val_indices):
        samples = np.asarray(ds.samples).astype(int)
        hl = int(getattr(ds, "line_ctx", 1)) // 2

        train_indices = np.asarray(train_indices, dtype=np.int64)
        val_indices = np.asarray(val_indices, dtype=np.int64)

        lt_train = samples[train_indices, :2]
        lt_val = samples[val_indices, :2]

        set_train = set(map(tuple, lt_train.tolist()))
        set_val = set(map(tuple, lt_val.tolist()))

        inter = set_train.intersection(set_val)
        if inter:
            raise RuntimeError(f"[LEAK] train/val share same (l,t)! examples={list(inter)[:5]}")

        if hl > 0:
            val_by_t = {}
            for (l, t) in set_val:
                val_by_t.setdefault(int(t), []).append(int(l))

            bad = []
            for (l, t) in set_train:
                t = int(t); l = int(l)
                if t in val_by_t:
                    ls = np.asarray(val_by_t[t], dtype=int)
                    if ls.size > 0 and np.min(np.abs(ls - l)) <= hl:
                        bad.append((l, t))
                        if len(bad) >= 10:
                            break
            if bad:
                raise RuntimeError(f"[LEAK-25D] train has neighbors within ±hl of val on same trace! examples={bad[:10]}")

        print("[CHK] split leak check passed ✅")

    # ==========================================================
    # ✅ Helper: 更全面的 split 泄漏检查（只用 samples 索引，不碰 __getitem__）
    # ==========================================================
    def check_split_leakage(ds, train_indices, val_indices, line_ctx=1, loow_lt_set=None, max_report=10):
        samples = np.asarray(ds.samples).astype(int)

        train_indices = np.asarray(train_indices, dtype=np.int64)
        val_indices = np.asarray(val_indices, dtype=np.int64)

        lt_train = samples[train_indices, :2].astype(int)
        lt_val = samples[val_indices, :2].astype(int)

        set_train = set(map(tuple, lt_train.tolist()))
        set_val = set(map(tuple, lt_val.tolist()))

        inter = set_train.intersection(set_val)
        if inter:
            ex = list(inter)[:max_report]
            raise RuntimeError(f"[LEAK][(l,t)] train/val share same (l,t)! examples={ex}")

        if loow_lt_set is not None and len(loow_lt_set) > 0:
            loow_lt_set = set((int(l), int(t)) for (l, t) in loow_lt_set)
            bad_val = [lt for lt in set_val if lt not in loow_lt_set]
            if bad_val:
                raise RuntimeError(f"[LOOW][LEAK] val contains non-loow (l,t)! examples={bad_val[:max_report]}")
            bad_train = [lt for lt in set_train if lt in loow_lt_set]
            if bad_train:
                raise RuntimeError(f"[LOOW][LEAK] train still contains loow (l,t)! examples={bad_train[:max_report]}")

        hl = int(line_ctx) // 2
        if hl > 0:
            val_by_t = {}
            for (l, t) in set_val:
                val_by_t.setdefault(int(t), []).append(int(l))

            bad25 = []
            for (l, t) in set_train:
                t = int(t); l = int(l)
                if t in val_by_t:
                    ls = np.asarray(val_by_t[t], dtype=int)
                    if ls.size > 0 and np.min(np.abs(ls - l)) <= hl:
                        bad25.append((l, t))
                        if len(bad25) >= max_report:
                            break
            if bad25:
                raise RuntimeError(f"[LEAK-25D] train overlaps val neighbor band (±hl) on same trace! examples={bad25}")

        print(f"[CHK-SPLIT] ok ✅  train_samples={len(train_indices)} val_samples={len(val_indices)} "
              f"train_unique_lt={len(set_train)} val_unique_lt={len(set_val)} hl={hl}")

    # ==========================================================
    # ✅ Helper: 标签通道健康检查（TRAIN/VAL 都建议跑）
    # ==========================================================
    def check_mod_channel_health(ds, indices, name="TRAIN", props_idx=(0, 1, 2), max_samples=50000, seed=0):
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            print(f"[HEALTH:{name}] empty indices, skip.")
            return

        rng = np.random.default_rng(int(seed))
        take = min(int(max_samples), int(indices.size))
        pick = rng.choice(indices, size=take, replace=False)

        samples = np.asarray(ds.samples).astype(int)
        ys = []
        ybls = []

        has_bl = hasattr(ds, "mod_bl") and (ds.mod_bl is not None)

        for gidx in pick:
            l, t, tau = samples[int(gidx)]
            y = ds.mod[int(l), int(t), list(props_idx), int(tau)].astype(np.float64)
            ys.append(y)
            if has_bl:
                yb = ds.mod_bl[int(l), int(t), list(props_idx), int(tau)].astype(np.float64)
                ybls.append(yb)

        Y = np.stack(ys, 0)
        finite = np.isfinite(Y).all(axis=1)
        fin_rate = float(finite.mean()) * 100.0

        Yf = Y[finite] if finite.any() else Y
        mean = Yf.mean(axis=0)
        std = Yf.std(axis=0)
        mn = Yf.min(axis=0)
        mx = Yf.max(axis=0)

        print(f"[HEALTH:{name}] N={take} finite={fin_rate:.2f}%")
        print(f"[HEALTH:{name}] mean={mean} std={std}")
        print(f"[HEALTH:{name}] min ={mn} max={mx}")

        for i, s in enumerate(std):
            if s < 1e-6:
                print(f"[HEALTH:{name}][WARN] channel[{i}] std≈0 (likely constant/empty).")

        if has_bl and len(ybls) > 0:
            YB = np.stack(ybls, 0)
            finite_b = np.isfinite(YB).all(axis=1)
            fin_rate_b = float(finite_b.mean()) * 100.0
            YBf = YB[finite_b] if finite_b.any() else YB
            mean_b = YBf.mean(axis=0)
            std_b = YBf.std(axis=0)
            print(f"[HEALTH:{name}][BL] finite={fin_rate_b:.2f}% mean={mean_b} std={std_b}")

    # ==========================================================
    # 构建数据集（defer_norm=True：split 后用 train-only 统计）
    # ==========================================================
    args._defer_blind_pseudo_bl = bool(
        getattr(args, "_pseudo_val_lt", None) is not None
        and getattr(args, "wells_xlsx", "") == ""
        and str(args.mode) == "full"
        and int(args.well_radius) == 0
        and float(args.far_keep_ratio) == 0.0
    )
    if args._defer_blind_pseudo_bl:
        print("[BLIND-TEST] defer all Mod-derived low-frequency preprocessing until after split; "
              "PW3 labels will be hidden from training batches.", flush=True)

    ds_kwargs = dict(
        angles_idx=tuple(args.angles), props_idx=tuple(args.props),
        win=args.win, time_stride=args.tstride, mode=args.mode,
        line_stride=args.line_stride, trace_stride=args.trace_stride,
        phase_line=args.phase_line, phase_trace=args.phase_trace,
        wells=wells, well_radius=args.well_radius, far_keep_ratio=args.far_keep_ratio,
        fdom_bl=args.lf_cut, dt=args.dt,
        build_bl=(not args._defer_blind_pseudo_bl),
        line_ctx=args.line_ctx,
        add_line_diff=True,
        add_time_position=bool(args.use_time_position),
    )

    ds_all = VolumeWindowDataset(
        stack4d, mod4d,
        **ds_kwargs,
        defer_norm=True,
        norm_seed=args.seed,
        norm_max_samples=20000,
        norm_scheme=args.norm_scheme
    )
    _need_norm_recompute = True

    n_all = len(ds_all)
    n_well = int(np.asarray(ds_all.is_well_sample).sum())
    print(f"[REPORT] samples={n_all:,}, well_labeled={n_well:,} ({100.0 * n_well / max(1, n_all):.2f}%)")

    # -------- Split: 优先 LOOW（留井/留井邻域），否则按 (l,t) 分组 --------
    all_idx = np.arange(len(ds_all), dtype=np.int64)
    is_well = np.asarray(ds_all.is_well_sample).astype(bool)
    rng = np.random.default_rng(args.seed)

    samples_arr = np.asarray(ds_all.samples).astype(int)  # [N,3] = (l,t,tau)
    lt_arr = samples_arr[:, :2].astype(int)               # [N,2] = (l,t)

    if "loow_pairs_vol" not in locals():
        loow_pairs_vol = []

    loow_lt_set = set((int(l), int(t)) for (l, t) in loow_pairs_vol)
    loow_indices = np.array([], dtype=np.int64)

    if len(loow_lt_set) > 0:
        loow_mask = np.array([(int(l), int(t)) in loow_lt_set for (l, t) in lt_arr], dtype=bool)
        loow_indices = np.where(loow_mask)[0].astype(np.int64)
        print(f"[LOOW] hold-out samples = {len(loow_indices)}  from wells(area) = {sorted(list(loow_lt_set))[:10]}")

    if getattr(args, "_pseudo_val_lt", None) is not None:
        # Marmousi2: PW3 is the only validation well. Its surrounding line band is
        # excluded from training so a line_ctx=11 patch cannot see the held-out well.
        core_l, core_t = map(int, args._pseudo_val_lt)
        core_mask = (lt_arr[:, 0] == core_l) & (lt_arr[:, 1] == core_t)
        val_indices = np.where(core_mask)[0].astype(np.int64)
        holdout_area = set(getattr(args, "_pseudo_holdout_lt_set", {(core_l, core_t)}))
        train_mask = np.array([(int(l), int(t)) not in holdout_area for l, t in lt_arr], dtype=bool)
        train_indices = all_idx[train_mask]
        train_indices = apply_25d_guard(ds_all, train_indices, val_indices)
        loow_lt_set = {(core_l, core_t)}
        if val_indices.size == 0:
            raise RuntimeError("PW3 validation samples were not found in the dataset.")
        print(f"[SPLIT][MARMousi2] train samples={len(train_indices)}; PW3 validation samples={len(val_indices)}; "
              f"excluded holdout area={len(holdout_area)} (including 2.5-D guard)")
    elif len(loow_indices) > 0:
        val_indices = np.unique(loow_indices).astype(np.int64)
        train_indices = np.setdiff1d(all_idx, val_indices, assume_unique=False).astype(np.int64)

        train_indices = apply_25d_guard(ds_all, train_indices, val_indices)
        print(f"[SPLIT][LOOW] train={len(train_indices)}  val={len(val_indices)} (VAL=only LOOW area)")
    else:
        uniq_lt, inv = np.unique(lt_arr, axis=0, return_inverse=True)
        gid = np.arange(len(uniq_lt), dtype=np.int64)
        rng.shuffle(gid)

        n_val_g = max(1, int(len(gid) * float(args.val_ratio)))
        val_g = set(gid[:n_val_g].tolist())

        val_mask = np.array([g in val_g for g in inv], dtype=bool)
        val_indices = np.where(val_mask)[0].astype(np.int64)
        train_indices = np.where(~val_mask)[0].astype(np.int64)

        train_indices = apply_25d_guard(ds_all, train_indices, val_indices)
        print(f"[SPLIT][GROUP-(l,t)] train={len(train_indices)}  val={len(val_indices)}  "
              f"(groups={len(uniq_lt)}, val_groups={len(val_g)})")

    # ✅ 强自检：同 (l,t) + 2.5D 邻域
    check_no_leak(ds_all, train_indices, val_indices)

    # ==========================================================
    # ✅ Train-only norm（用 Dataset 自带 recompute_norm_stats，确保 _norm_ready=True）
    #   - 只用 train_indices
    #   - 排除 val 的 (l,t) + 2.5D 邻域（同 trace & |Δl|<=hl）
    # ==========================================================
    if _need_norm_recompute:
        samples = np.asarray(ds_all.samples).astype(int)
        lt_val = samples[np.asarray(val_indices, dtype=np.int64), :2].astype(int)
        exclude_lt = set((int(l), int(t)) for (l, t) in lt_val)

        hl = int(getattr(ds_all, "line_ctx", 1)) // 2
        if hl > 0 and len(exclude_lt) > 0:
            ex2 = set()
            for (lv, tv) in exclude_lt:
                for l2 in range(int(lv) - hl, int(lv) + hl + 1):
                    if 0 <= l2 < ds_all.L:
                        ex2.add((int(l2), int(tv)))
            exclude_lt |= ex2

        train_well_label_indices = train_indices[np.asarray(ds_all.is_well_sample, dtype=bool)[train_indices]]
        if train_well_label_indices.size == 0:
            raise RuntimeError("No training-well labels remain after the spatial holdout guard.")
        ds_all.recompute_norm_stats(
            train_indices=train_indices,
            label_indices=train_well_label_indices,
            exclude_lt=exclude_lt,
            max_samples=20000,
            seed=args.seed,
            verbose=True
        )

    if bool(getattr(args, "_defer_blind_pseudo_bl", False)):
        train_well_label_indices = train_indices[
            np.asarray(ds_all.is_well_sample, dtype=bool)[train_indices]
        ]
        train_well_lt = sorted({
            (int(samples_arr[i, 0]), int(samples_arr[i, 1]))
            for i in train_well_label_indices
        })
        expected_wells = int(getattr(args,"_expected_train_wells",4))
        if len(train_well_lt) != expected_wells:
            raise RuntimeError(f"Expected {expected_wells} supervised wells; got {train_well_lt}")
        if args.internal_holdout_line is not None and reserved_pw3 in set(train_well_lt):
            raise RuntimeError("Reserved PW3 labels entered an inner training fold")
        ds_all.build_bandlimited_labels(
            allowed_lt=train_well_lt, log_label="TRAIN_PSEUDO_WELLS_ONLY"
        )
        ds_all.set_label_visibility(allowed_lt=train_well_lt)
        heldout_lt = tuple(map(int, args._pseudo_val_lt))
        if heldout_lt in set(train_well_lt):
            raise RuntimeError("PW3 holdout location unexpectedly appears in the training label allow-list.")
        print(
            f"[BLIND-TEST][AUDIT] train low-frequency traces={len(train_well_lt)}; "
            f"PW3={heldout_lt} excluded from low-frequency filtering, Y normalization, "
            f"and all training-batch Mod labels.", flush=True
        )

    # ✅ norm 后再做更全面 split 检查（最稳）
    check_split_leakage(
        ds_all,
        train_indices=train_indices,
        val_indices=val_indices,
        line_ctx=getattr(args, "line_ctx", 1),
        loow_lt_set=loow_lt_set if len(loow_lt_set) > 0 else None,
    )

    # === 3) 构造子集 ===
    train_set = torch.utils.data.Subset(ds_all, train_indices.tolist())
    val_set = torch.utils.data.Subset(ds_all, val_indices.tolist())

    print(f"[SPLIT] train={len(train_set)} (wells={int(is_well[train_indices].sum())}), "
          f"val={len(val_set)} (wells={int(is_well[val_indices].sum())})")
    if getattr(args, "wells_xlsx", "") == "" and getattr(args, "_pseudo_val_lt", None) is not None:
        train_well_idx = train_indices[np.asarray(ds_all.is_well_sample, dtype=bool)[train_indices]]
        val_well_idx = val_indices[np.asarray(ds_all.is_well_sample, dtype=bool)[val_indices]]
        n_train_wells = len(set(tuple(x) for x in samples_arr[train_well_idx, :2].astype(int).tolist()))
        n_val_wells = len(set(tuple(x) for x in samples_arr[val_well_idx, :2].astype(int).tolist()))
        print(f"[MARM-OUSI-SPLIT] train unique well locations={n_train_wells}; "
              f"held-out validation locations={n_val_wells}; "
              f"far_keep_ratio={args.far_keep_ratio}; well_radius={args.well_radius}")
        if int(args.well_radius) != 0:
            raise RuntimeError("Marmousi2 pseudo-well experiment requires --well_radius 0; only well-center labels are supervised.")
        if n_train_wells != int(getattr(args,"_expected_train_wells",4)) or n_val_wells != 1:
            raise RuntimeError(
                f"Expected 4 training pseudo-wells and 1 held-out pseudo-well, got {n_train_wells} and {n_val_wells}."
            )

    # For the Marmousi2 pseudo-well experiment, PW3 is a final blind test:
    # it is not evaluated per epoch, used for early stopping, or used for checkpoint selection.
    blind_pseudo_test = bool(getattr(args, "_defer_blind_pseudo_bl", False))
    if blind_pseudo_test:
        print("[BLIND-TEST] PW3 will be evaluated only once after the fixed-epoch training run; "
              "it will not drive early stopping or checkpoint selection.", flush=True)

    # 标签通道健康检查（强烈建议）
    train_well_label_indices = train_indices[np.asarray(ds_all.is_well_sample, dtype=bool)[train_indices]]
    check_mod_channel_health(ds_all, train_well_label_indices, name="TRAIN_WELLS_ONLY",
                             props_idx=tuple(args.props), seed=args.seed)
    # Do not inspect PW3 elastic-label statistics before the final post-training test.

    # === 4) Loader（保持你原来的采样器不动）===
    cuda_on = (torch.device(args.device).type == "cuda")

    def compute_trace_grad_weights(ds, subset_indices, k=1.5, eps=1e-6):
        """
        根据纵向一阶差分的平均幅度估计难度；返回与 subset_indices 对齐的一维权重
        """
        import numpy as np
        subset_indices = np.asarray(subset_indices, dtype=np.int64)
        w = np.ones(subset_indices.size, dtype=np.float32)
        well_pos = np.flatnonzero(np.asarray(ds.is_well_sample, dtype=bool)[subset_indices])
        if well_pos.size == 0:
            return w
        L, Tn, C, N = ds.stack.shape
        grads = []
        for pos in well_pos:
            idx = int(subset_indices[int(pos)])
            l, t, tau = ds.samples[idx]
            tau_l = max(0, int(tau) - 1)
            tau_r = min(N - 1, int(tau) + 1)
            y_l = ds.mod[int(l), int(t), ds.props_idx, tau_l]
            y_r = ds.mod[int(l), int(t), ds.props_idx, tau_r]
            grads.append(np.abs(y_r - y_l).mean())
        g = np.asarray(grads, dtype=np.float32)
        g = (g - g.min()) / (g.max() - g.min() + eps)
        w[well_pos] = 1.0 + k * g
        return w

    from collections import defaultdict

    def build_trace_index_table(ds, subset_indices):
        table = defaultdict(list)
        for gidx in subset_indices:
            l, t, tau = ds.samples[int(gidx)]
            table[(int(l), int(t))].append(int(gidx))
        for k in list(table.keys()):
            table[k].sort(key=lambda gi: int(ds.samples[gi][2]))
        return dict(table)

    def build_line_index_table(ds, subset_indices):
        """
        key = (t, tau)  -> indices sorted by l
        """
        table = defaultdict(list)
        for gidx in subset_indices:
            l, t, tau = ds.samples[int(gidx)]
            table[(int(t), int(tau))].append(int(gidx))
        for k in table.keys():
            table[k].sort(key=lambda gi: int(ds.samples[gi][0]))
        return dict(table)

    # ✅ 训练子集索引 subset_idx（只做一次）
    subset_idx = np.asarray(train_set.indices, dtype=np.int64)

    # ✅ 非井样本权重表（只做一次）
    w_train = compute_trace_grad_weights(ds_all, subset_idx, k=1.5)
    weight_table = {int(gidx): float(w) for gidx, w in zip(subset_idx, w_train)}

    # ✅ trace_table / line_table（只做一次）
    trace_table = build_trace_index_table(ds_all, subset_idx)
    print(f"[TRACE-TABLE] traces={len(trace_table)} (train subset)")
    line_table = build_line_index_table(ds_all, subset_idx)
    print(
        f"[LINE-TABLE] keys={len(line_table)}  example_key={next(iter(line_table.keys())) if len(line_table) > 0 else None}")

    # ==========================
    # train_loader：训练池包含无标签地震样本；Student-t/LF监督由 well_mask 限定在4口训练伪井。
    # batch 中保留一定井样本，同时利用非井地震进行 AVO/重建/横向结构约束。
    # ==========================
    sparse_well_only = (
        str(args.mode) == "wellhood"
        and int(args.well_radius) == 0
        and float(args.far_keep_ratio) <= 0.0
        and len(getattr(args, "_pseudo_val_lt", [])) == 2
    )
    sampler_min_well = min(int(args.batch), len(train_set)) if sparse_well_only else int(args.well_min_per_batch)
    sampler_trace_block = 1 if sparse_well_only else 12
    sampler_line_quota = 0.0 if sparse_well_only else float(args.line_quota)
    sampler_patch_quota = 0.0 if sparse_well_only else float(getattr(args, "patch_quota", 0.5))
    print(
        f"[SAMPLER-CONFIG] sparse_well_only={sparse_well_only}; min_well={sampler_min_well}; "
        f"trace_block={sampler_trace_block}; line_quota={sampler_line_quota:.2f}; "
        f"patch_quota={sampler_patch_quota:.2f}"
    )

    if blind_pseudo_test:
        print(
            "[SUPERVISION-AUDIT] Student-t/pointwise/LF well supervision is restricted to "
            "the four training pseudo-wells; non-well and PW3 Mod labels are hidden in dataset batches.",
            flush=True
        )

    train_loader = DataLoader(
        ds_all,
        batch_sampler=WellBalancedBatchSampler(
            subset=train_set,
            is_well_full=ds_all.is_well_sample,
            batch_size=args.batch,
            min_well=sampler_min_well,
            seed=args.seed,
            drop_last=False,
            nonwell_weight_table=weight_table,

            trace_index_table=trace_table,
            trace_block=sampler_trace_block,
            prefer_consecutive=True,

            line_index_table=line_table,
            line_block=args.line_block,
            line_quota=sampler_line_quota,
            prefer_line_consecutive=True,

            samples_full=ds_all.samples,
            patch_quota=sampler_patch_quota,
            patch_line_block=getattr(args, "patch_line_block", 16),
            patch_tau_block=getattr(args, "patch_tau_block", 8),
            patch_tau_stride=getattr(ds_all, "time_stride", 1),
            patch_min_keep=getattr(args, "patch_min_keep", 32),

            debug_first=3,
            debug_every=200,
        ),
        num_workers=0,
        pin_memory=cuda_on,
        collate_fn=_collate,
    )

    # ✅ val_loader：只用 val_set，不 shuffle
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=cuda_on,
        drop_last=False,
        collate_fn=_collate
    )

    # =========================
    # Dense nonwell loader is diagnostic-only (synthetic full-grid metrics/continuity); it is not used for gradients or checkpoint selection.
    # =========================
    nonwell_all = np.where(~is_well)[0]
    rng = np.random.default_rng(args.seed + 999)
    rng.shuffle(nonwell_all)

    cont_N = min(len(nonwell_all), 10000)   # 20万点一般就很稳
    cont_indices = nonwell_all[:cont_N]
    cont_set = torch.utils.data.Subset(ds_all, cont_indices.tolist())

    cont_loader = DataLoader(
        cont_set,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=cuda_on,
        drop_last=False,
        collate_fn=_collate
    )
    print(f"[CONT-LOADER] nonwell samples for continuity = {len(cont_set)}")


    # ---- device ----
    device = torch.device(args.device)
    # ---- 真实弹性正演：相邻采样点 Aki-Richards + 35-Hz Ricker 卷积 ----
    angle_degrees = list(getattr(args, "angle_degs", [5.0, 15.0, 25.0]))
    if len(angle_degrees) != len(args.angles):
        raise ValueError(
            f"--angle_degs has {len(angle_degrees)} values but --angles selects {len(args.angles)} stacks. "
            "Please provide one physical incidence angle for each selected stack."
        )
    print(f"[PHYS] Aki-Richards angles(deg)={angle_degrees}; "
          f"Ricker={args.dominant_freq:.2f} Hz; dt={args.dt:.6f} s; "
          f"wavelet_len={args.physics_wavelet_len}")
    if int(args.physics_wavelet_len) % 2 == 0:
        raise ValueError("physics_wavelet_len must be odd for centered same-length convolution.")
    if int(args.physics_wavelet_len) > int(args.win):
        raise ValueError("physics_wavelet_len cannot exceed win; increase --win or shorten the wavelet.")
    if int(args.win) < int(args.physics_wavelet_len) + 2:
        print("[PHYS][WARN] The window has little margin beyond the wavelet support; inspect edge effects.", flush=True)

    physics_model = AkiRichardsRickerPhysics(
        angle_degs=angle_degrees,
        dominant_freq=args.dominant_freq,
        dt=args.dt,
        wavelet_len=args.physics_wavelet_len,
        smooth_sigma=args.physics_smooth_sigma,
        wavelet_phase_deg=args.physics_phase_deg,
    ).to(device)

    # Calibrate processed-seismic amplitude before asking the inverse network to
    # reproduce it. Never read nonwell, internal-holdout or PW3 elastic labels.
    physics_initialization = None
    if args.calibrate_physics_from_training_wells:
        visible = sorted({tuple(map(int, samples_arr[i, :2])) for i in train_well_label_indices})
        physics_initialization = calibrate_training_well_physics(
            physics_model, ds_all.mod, ds_all.stack, visible,
            props_idx=ds_all.props_idx, angles_idx=ds_all.angles_idx)
        print("[TRAIN-WELL-PHYSICS-CALIBRATION]", json.dumps(physics_initialization), flush=True)

    # 物理一致性损失（带限先验 + 岩石物理先验）
    physics_loss_fn = PhysicsInformedLossLearnable(
        physics_model=physics_model,
        physics_weight=getattr(args, "physics_loss_weight", 0.15),
        prior_weight=getattr(args, "prior_weight", 0.08),
        avo_weight=getattr(args, "avo_weight", 1.0),
        rp_weight=getattr(args, "rp_weight", 0.02),
        x_mean=ds_all.X_mean,
        x_std=ds_all.X_std,
        standardize=True,
        vp_vs_bounds=(tuple(physics_initialization['vs_vp_bounds'])
                      if physics_initialization else (0.4, 0.7)),
        rho_min=(physics_initialization['rho_min'] if physics_initialization else 1.9),
    )

    # 构造完之后（在进入训练循环前）再用命令行参数覆盖一次权重
    physics_loss_fn.physics_weight = float(args.physics_loss_weight)
    base_phys_w = physics_loss_fn.physics_weight

    print(f"[INIT] physics_weight={base_phys_w:.4e}, prior_weight={physics_loss_fn.prior_weight:.4e}")

    # ---- 主网络：Advanced_BNN 作为逆问题网 + ForwardNet 作为 VAIM 正演网 ----
    # ✅ 2.5D 后：in_dim 不再是 A*win，因为 X 不再 flatten

    num_props = len(args.props)  # 3 (VP, VS, RHOB)

    # ✅ 你需要在 argparse 里有 args.line_ctx（比如 7），没有就先默认 1
    line_ctx = getattr(args, "line_ctx", 1)
    A = len(args.angles)
    add_line_diff = bool(getattr(ds_all, "add_line_diff", False))  # ✅ 以 dataset 为准
    in_ch = ((2 * A) if add_line_diff else A) + int(getattr(ds_all, "add_time_position", False))

    print(f"[NET][SYNC] ds_all.add_line_diff={add_line_diff} -> encoder_in_ch={in_ch} (A={A})")

    cnn_encoder = CNNEncoder2D25D(
        in_ch,  # ✅ 第一个参数用位置传，避免关键字不匹配
        line_ctx=line_ctx,
        win=args.win,
        feat_dim=args.hidden
    ).to(device)
    setattr(args, "add_line_diff", add_line_diff)
    # 2) 小 BNN 头：把 CNN feature -> 属性（不变）
    attr_head = SmallBNNHeadSeqMVT(
        in_dim=args.hidden,
        hidden=args.hidden,
        win=args.win,
        out_dim=num_props,   # 这里还是 3
        bayes=args.bayes,
        n_comp=getattr(args, "n_comp", 3),
    ).to(device)

    # 3) 把 encoder + head 打成一个 AttrBNN，接口兼容 inv_net
    class AttrBNN(nn.Module):
        def __init__(self, encoder, head):
            super().__init__()
            self.encoder = encoder
            self.head = head

            # 记录 encoder 期望的输入通道数（Conv2d 的 in_channels）
            try:
                self._enc_in_ch = int(self.encoder.conv1.in_channels)
            except Exception:
                self._enc_in_ch = None

        def forward(self, X, return_kl: bool = True):
            # 防呆：4D 输入时检查通道数是否匹配
            if (self._enc_in_ch is not None) and torch.is_tensor(X) and (X.dim() == 4):
                xin = int(X.size(1))
                if xin != self._enc_in_ch:
                    raise RuntimeError(
                        f"[AttrBNN][SHAPE] Encoder expects in_ch={self._enc_in_ch}, but got X.shape={tuple(X.shape)}. "
                        f"Hint: if you enabled dataset add_line_diff, encoder n_angles should be 2*A; "
                        f"if not, set add_line_diff=False or rebuild the encoder."
                    )

            h = self.encoder(X)  # [B,C,line_ctx,win] -> [B,feat_dim]

            out = self.head(h, return_kl=return_kl)

            # mixture-mean 版：head 可能返回 4 项
            if isinstance(out, (tuple, list)) and len(out) >= 4:
                mu, chol_params, kl, extra = out[:4]
                return mu, chol_params, kl, extra
            elif isinstance(out, (tuple, list)) and len(out) >= 3:
                mu, chol_params, kl = out[:3]
                return mu, chol_params, kl
            else:
                raise RuntimeError(
                    f"[AttrBNN] Unexpected head output type={type(out)} "
                    f"len={len(out) if isinstance(out, (tuple, list)) else 'NA'}"
                )

    inv_net = AttrBNN(cnn_encoder, attr_head).to(device)

    # 4) 用物理版 BNN-VAIM wrapper：d_rec 直接来自 physics_core（不变）
    model = BNNVAIMPhysics(
        attr_net=inv_net,
        physics_model=physics_model,
        denormalize_fn=ds_all.denormalize_y,
        n_angles=len(args.angles),
        win=args.win,
        x_mean=ds_all.X_mean,
        x_std=ds_all.X_std,
    ).to(device)

    if not hasattr(args, "student_df"):
        args.student_df = 6.0

    model.student_df = float(args.student_df)
    print(f"[MVT] unified student_df = {model.student_df:.3f}")
    # --- 温度缩放模块（针对属性通道） ---
    temp_scale = PerChannelTemp(C=num_props).to(device)
    temp_scale.tau_raw.requires_grad_(False)  # legacy placeholder; not part of joint Student-t likelihood

    # ====== 温度缩放：给 VP/VS 更大的初始 τ，RHOB 稍微小一点 ======
    # 你的 PerChannelTemp 里面是用 softplus(tau_raw) 做的正数约束，
    # 所以这里用 softplus 的反函数来设定初值：
    with torch.no_grad():
        # 目标温度：VP、VS 取 3.0，RHOB 取 1.5（可以以后再调）
        base_tau = torch.tensor([3.0, 3.0, 1.5], device=device)
        # softplus^{-1}(y) = log(exp(y) - 1)
        temp_scale.tau_raw.copy_(torch.log(torch.exp(base_tau) - 1.0))

    print("[TEMP][INFO] Legacy channel temperature is NOT used by the joint Student-t "
          "likelihood or final PW3 calibration. Report raw predictive intervals; "
          "fit any future post-hoc calibration only on internal training-well folds.", flush=True)


    # ---- 两个优化器：主网(= inv_net+fwd_net+temp_scale) + 可学习物理 ----
    if not hasattr(args, "lr_phys"):
        args.lr_phys = args.lr_main * 0.3  # 如果命令行没给，就默认 0.3× 主学习率

    optimizer_main = torch.optim.AdamW(
        list(inv_net.parameters()),
        lr=args.lr_main, weight_decay=args.weight_decay
    )

    optimizer_phys = torch.optim.AdamW(
        physics_model.parameters(),
        lr=args.lr_phys,
        weight_decay=0.0
    )

    scheduler_main = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_main, T_max=args.epochs, eta_min=args.lr_main * 0.01
    )

    # best / early stopping state
    # ----------------------------
    best_val_mse = float("inf")
    best_val_r2 = float("-inf")
    best_epoch = -1
    bad_epochs = 0

    # 判定阈值（避免浮点抖动导致“伪提升”）
    mse_eps = getattr(args, "mse_eps", 1e-6)
    r2_eps = getattr(args, "r2_eps", 1e-4)
    patience = getattr(args, "patience", 20)  # 没有就默认 20

    train_hist = []
    val_hist = []

    print(f"开始训练：device={device}  hidden={args.hidden}")
    print(f"物理损失权重={args.physics_loss_weight}  β_kl={args.beta_kl}")
    print(f"[PHYS] angles(deg)={angle_degrees}")

    # === 3.2 物理核 warm-up 冻结 / 解冻 ===
    warmup_phys = int(getattr(args, "warmup_phys", 10))  # 前 warmup_phys 个 epoch 不启用 physics、不更新物理核
    phys_ramp_len = int(getattr(args, "phys_ramp_len", 5))  # 解冻后 ramp 到 base_phys_w

    # 冻结 physics_core（如果存在）
    if physics_model is not None:
        for p in physics_model.parameters():
            p.requires_grad_(False)
    print(f"[PHYS] freeze physics_core for first {warmup_phys} epochs.")

    # ===== EMA 自动平衡器：只创建一次，跨 epoch 累积 =====
    # ✅ 若你已经把 train 收敛成“只保留 physics/lat/vaim/kl/recon”，
    #    这里 names 就别再放 seq/freq/lowfreq/rho_hf 这类项，避免混乱。
    loss_balancer = EMALossBalancer(
        names=["recon", "kl"],  # ✅ 对齐：你要保留的 EMA 项（只平衡 recon / kl）
        decay=0.99,
        target=1.0,
        clamp_min=0.05,
        clamp_max=20.0,
        warmup_steps=100,
        device=device
    )
    global_step = 0
    print("[EMA] Loss balancer enabled (EMA normalization).")

    phys_norm = PhysEMANormalizer(decay=0.99, device=device)
    loss_shifter = LossShiftEMA(decay=0.99, device=device)

    # ---- 基础权重 ----
    base_phys_w = float(getattr(args, "physics_loss_weight", 0.0))
    base_lambda = float(getattr(args, "well_loss_weight", 0.0))

    # well schedule（沿用你原来的）
    well_warm = int(getattr(args, "well_warm", 3))
    well_cool_start = int(getattr(args, "well_cool_start", 10))
    well_min = float(getattr(args, "well_min", float(args.well_min_ratio) * base_lambda))

    # lat / dt / recon / eval_Tmc（用于对齐 train/eval）
    lambda_lat = float(getattr(args, "lambda_lat", 0.02))
    warm_lat_ep = int(getattr(args, "warm_lat_ep", 5))
    lat_max_gap = int(getattr(args, "lat_max_gap", 8))
    lambda_recon = float(getattr(args, "lambda_recon", 0.02))
    eval_Tmc = int(getattr(args, "eval_Tmc", 8))
    dt = float(getattr(args, "dt", 0.001))

    # 温度缩放提前解冻一点，让它参与更多训练
    warmup_temp = max(3, int(args.epochs * 0.3))

    # ====== 循环前：解包出 core_inv（你原逻辑保留，不动）======
    if isinstance(model, torch.nn.DataParallel):
        _net = model.module
    else:
        _net = model
    core_inv = getattr(_net, "inv_net", _net)

    # 循环前先挑一个井位作为默认检查井（你原逻辑保留）
    if hasattr(ds_all, "_wells_set") and len(ds_all._wells_set) > 0:
        l0, t0 = next(iter(ds_all._wells_set))
    else:
        l0, t0 = ds_all.stack.shape[0] // 2, ds_all.stack.shape[1] // 2

    # ================== 训练主循环 ==================
    for ep in range(1, args.epochs + 1):

        # ===============================
        # ✅ VAIM 权重：warmup + ramp（你原逻辑保留）
        # ===============================
        base_vaim = float(getattr(args, "lambda_vaim", 0.0))
        warm_vaim_ep = int(getattr(args, "warm_vaim_ep", 0))
        vaim_ramp_len = int(getattr(args, "vaim_ramp_len", 5))

        if base_vaim <= 0.0:
            cur_lambda_vaim = 0.0
        elif ep <= warm_vaim_ep:
            cur_lambda_vaim = 0.0
        else:
            prog = (ep - warm_vaim_ep) / float(max(1, vaim_ramp_len))
            prog = max(0.0, min(1.0, prog))
            cur_lambda_vaim = base_vaim * prog

        # === 解冻 τ ===
        # Legacy temperature branch intentionally disabled: joint Student-t samples
        # come from the learned 3x3 scale matrix, not a disconnected tau parameter.
        if False and (temp_scale is not None) and (ep == warmup_temp):
            temp_scale.tau_raw.requires_grad_(True)
            try:
                tau_now = torch.nn.functional.softplus(temp_scale.tau_raw).detach().cpu().numpy()
            except Exception:
                tau_now = None
            print(f"[TEMP] per-channel tau unfrozen at epoch {ep}, tau = {tau_now}")

        # === 到达 warmup_phys+1 时，解冻物理核 + 重置 phys_norm ===
        if (physics_model is not None) and (ep == warmup_phys + 1):
            for p in physics_model.parameters():
                p.requires_grad_(True)
            print(f"[PHYS] unfreeze physics_core at epoch {ep}.")

            if phys_norm is not None:
                phys_norm.inited = False
                phys_norm._ema_misfit = None
                phys_norm._ema_prior = None
                print("[PHYS] reset PhysEMANormalizer at physics enable epoch.")

        # --- physics 权重：warmup=0；解冻后 ramp 到 base_phys_w ---
        if physics_loss_fn is not None:
            if ep <= warmup_phys:
                # 例如给一个小权重，而不是 0
                physics_loss_fn.physics_weight = base_phys_w * 0.2
            else:
                prog = (ep - warmup_phys) / float(max(1, phys_ramp_len))  # ep=warmup+1 -> 1/ramp
                prog = max(0.0, min(1.0, prog))
                physics_loss_fn.physics_weight = base_phys_w * prog

        # --- 井项：升温 → 线性降到 well_min ---
        if ep <= well_warm:
            cur_lambda = base_lambda * (ep / float(max(1, well_warm)))
        elif ep >= well_cool_start:
            span = max(1, args.epochs - well_cool_start)
            frac = min(1.0, (ep - well_cool_start) / float(span))
            cur_lambda = base_lambda - (base_lambda - well_min) * frac
        else:
            cur_lambda = base_lambda

        # === 本 epoch 是否更新物理核 ===
        w_phys_now = float(getattr(physics_loss_fn, "physics_weight", 0.0)) if physics_loss_fn is not None else 0.0
        if (ep <= warmup_phys) or (physics_model is None) or (w_phys_now <= 0.0):
            optimizer_phys_ep = None
        else:
            optimizer_phys_ep = optimizer_phys

        # --------- 1) 训练（对齐你的对齐版 train：physics/lat/vaim/kl/recon + loss_balancer）---------
        tr = train_epoch_vaim(
            model, train_loader,
            optimizer_main, optimizer_phys_ep,
            args.beta_kl, device,
            physics_loss_fn=physics_loss_fn,
            phys_norm=phys_norm,
            lambda_well=cur_lambda,  # existing well loss coefficient
            well_channel_weights=tuple(args.well_channel_weights),
            denormalize_fn=ds_all.denormalize_y,
            kl_scheduler=cyclical_beta,
            epoch_idx=ep,
            temp_scale=temp_scale,
            auto_w_phys=False,
            # ✅ 对齐关键超参
            lambda_lat=lambda_lat,
            warm_lat_ep=warm_lat_ep,
            lat_max_gap=lat_max_gap,
            dt=dt,

            fdom_vaim=float(getattr(args, "dominant_freq", 45.0)),
            lambda_vaim=cur_lambda_vaim,
            lambda_recon=lambda_recon,

            # ✅ 只平衡你保留的辅项（recon/kl）
            loss_balancer=loss_balancer,
            global_step_start=global_step,

            # debug
            warmup_phys=warmup_phys,
            phys_debug_epochs=(warmup_phys, warmup_phys + 1, warmup_phys + 2),
            print_ema_every=200,
            grad_debug_every=200
        )
        global_step += len(train_loader)

        # --------- 2) Validation policy ---------
        # PW3 is a final blind test in the Marmousi2 experiment. Do not query its
        # labels during training, early stopping, or checkpoint selection.
        if blind_pseudo_test:
            _nan = float("nan")
            va = {
                "loss": _nan, "mse": _nan, "r2": _nan, "attr_loss": _nan,
                "vaim_loss": _nan, "recon_term": _nan, "kl_w": _nan,
                "physics_loss": _nan, "well_loss": _nan, "well_term": _nan,
                "lat": _nan, "lat_pairs": 0,
            }
            print("[BLIND-TEST] skip PW3 evaluation during training.", flush=True)
        else:
            va = eval_epoch_vaim(
                model, val_loader, device,
                physics_loss_fn=physics_loss_fn,
                denormalize_fn=ds_all.denormalize_y,
                beta_kl=args.beta_kl,
                temp_scale=temp_scale,
                lambda_recon=lambda_recon,
                phys_norm=phys_norm,
                y_mean_t=ds_all.Y_mean,
                y_std_t=ds_all.Y_std,
                eval_Tmc=eval_Tmc,
                epoch_idx=ep,
                lambda_lat=lambda_lat,
                warm_lat_ep=warm_lat_ep,
                lat_max_gap=lat_max_gap,
                dt=dt,
                lambda_vaim=cur_lambda_vaim,
                lambda_well=float(cur_lambda),
                desc="Validation",
            )

        # ==========================================================
        # CONT dense non-well validation
        # mode=well 且 far_keep_ratio=0.0 时，cont_loader 可能为空，需要跳过
        # ==========================================================
        do_cont_eval = (
                (not blind_pseudo_test)
                and cont_loader is not None
                and hasattr(cont_loader, "dataset")
                and len(cont_loader.dataset) > 0
        )

        if do_cont_eval:
            va_cont = eval_epoch_vaim(
                model, cont_loader, device,
                physics_loss_fn=physics_loss_fn,
                denormalize_fn=ds_all.denormalize_y,
                beta_kl=args.beta_kl,
                temp_scale=temp_scale,
                lambda_recon=lambda_recon,
                phys_norm=phys_norm,
                y_mean_t=ds_all.Y_mean,
                y_std_t=ds_all.Y_std,
                lambda_well=0.0,

                eval_Tmc=eval_Tmc,
                epoch_idx=ep,
                lambda_lat=lambda_lat,
                warm_lat_ep=warm_lat_ep,
                lat_max_gap=lat_max_gap,
                dt=dt,
                lambda_vaim=cur_lambda_vaim,
                desc="CONT"
            )
            print("[DBG] va_cont keys =", sorted(list(va_cont.keys()))[:50])

        else:
            print("[CONT][SKIP] cont_loader is empty. This is expected when mode='well' and far_keep_ratio=0.0.",
                  flush=True)

            va_cont = {
                "loss": float("nan"),
                "cont_trace_pairs": 0,
                "cont_line_pairs": 0,
                "cont_trace_ncc": float("nan"),
                "cont_line_ncc": float("nan"),
                "cont_trace_l1": float("nan"),
                "cont_line_l1": float("nan"),
            }
        tp = va_cont.get("cont_trace_pairs", va_cont.get("cont_trace", {}).get("pairs", 0))
        lp = va_cont.get("cont_line_pairs", va_cont.get("cont_line", {}).get("pairs", 0))

        tn = va_cont.get("cont_trace_ncc", va_cont.get("cont_trace", {}).get("mean_ncc", float("nan")))
        tl = va_cont.get("cont_trace_l1", va_cont.get("cont_trace", {}).get("mean_l1", float("nan")))
        ln = va_cont.get("cont_line_ncc", va_cont.get("cont_line", {}).get("mean_ncc", float("nan")))
        ll = va_cont.get("cont_line_l1", va_cont.get("cont_line", {}).get("mean_l1", float("nan")))

        print(
            f"[CONT@NONWELL] trace_pairs={tp} line_pairs={lp} | ncc(trace/line)={tn:.4f}/{ln:.4f} l1(trace/line)={tl:.3f}/{ll:.3f}")

        # --------- 3) LR 调度 ---------
        scheduler_main.step()
        # 物理核的 lr 只有在开始更新之后才衰减
        if ep > warmup_phys and ep >= 10 and (ep % 2 == 0):
            for pg in optimizer_phys.param_groups:
                pg["lr"] = max(pg["lr"] * 0.5, args.lr_phys * 0.01)

        lr_main = optimizer_main.param_groups[0]["lr"]
        lr_phys = optimizer_phys.param_groups[0]["lr"]
        tr["_lr_main"] = lr_main
        tr["_lr_phys"] = lr_phys

        train_hist.append(tr)
        val_hist.append(va)

        # === 记录当前 per-channel τ（对齐：eval/train 都可能返回 _tau；这里仍以 temp_scale 为准）===
        try:
            with torch.no_grad():
                tau_now = torch.nn.functional.softplus(temp_scale.tau_raw).detach().cpu().numpy() + 1.0
            tr["tau_vp"] = float(tau_now[0]) if tau_now.shape[0] > 0 else float("nan")
            tr["tau_vs"] = float(tau_now[1]) if tau_now.shape[0] > 1 else float("nan")
            tr["tau_rhob"] = float(tau_now[2]) if tau_now.shape[0] > 2 else float("nan")
        except Exception:
            tr["tau_vp"] = tr["tau_vs"] = tr["tau_rhob"] = float("nan")

        # === physics 当前权重 ===
        try:
            w_phys_now = float(getattr(physics_loss_fn, "physics_weight", 0.0)) if physics_loss_fn is not None else 0.0
        except Exception:
            w_phys_now = 0.0

        # === safe getter（防 KeyError + 自动兜底 mse_for_log）===
        def _g(d, k, default=0.0):
            try:
                v = d.get(k, default)
                if v is None:
                    return float(default)
                return float(v)
            except Exception:
                return float(default)

        # =========================
        # 取指标（补齐版）
        # =========================

        # train 指标（与你 train 返回对齐）
        tr_loss = _g(tr, "loss")
        tr_mse = _g(tr, "mse", _g(tr, "mse_for_log", float("nan")))
        tr_attr = _g(tr, "attr_loss", float("nan"))
        tr_vaim = _g(tr, "vaim_loss", float("nan"))
        tr_recon = _g(tr, "recon_term", 0.0)
        tr_klw = _g(tr, "kl_w", 0.0)
        tr_phys = _g(tr, "physics_loss")
        tr_lat = _g(tr, "lat")
        tr_lat_pairs = int(tr.get("lat_pairs", 0) or 0)

        # well（如果你 train 里返回的是 well_term 更合理就优先）
        well_tr_raw = _g(tr, "well_loss", 0.0)
        well_tr_term = _g(tr, "well_term", 0.0)

        # val 指标（与你 eval 返回对齐）
        va_loss = _g(va, "loss")
        va_mse = _g(va, "mse", _g(va, "mse_for_log", float("nan")))
        va_attr = _g(va, "attr_loss", float("nan"))
        va_vaim = _g(va, "vaim_loss", float("nan"))
        va_recon = _g(va, "recon_term", 0.0)
        va_klw = _g(va, "kl_w", 0.0)
        va_phys = _g(va, "physics_loss")
        va_lat = _g(va, "lat")
        va_lat_pairs = int(va.get("lat_pairs", 0) or 0)
        va_r2 = _g(va, "r2", float("nan"))

        well_va_raw = _g(va, "well_loss", 0.0)
        well_va_term = _g(va, "well_term", 0.0)

        # cont（dense nonwell）
        cont_loss = _g(va_cont, "loss")
        cont_trace_pairs = int(va_cont.get("cont_trace_pairs", 0) or 0)
        cont_line_pairs = int(va_cont.get("cont_line_pairs", 0) or 0)
        cont_trace_ncc = _g(va_cont, "cont_trace_ncc", float("nan"))
        cont_line_ncc = _g(va_cont, "cont_line_ncc", float("nan"))
        cont_trace_l1 = _g(va_cont, "cont_trace_l1", float("nan"))
        cont_line_l1 = _g(va_cont, "cont_line_l1", float("nan"))

        # =========================
        # 打印（补齐版）
        # =========================
        print(
            f"[CHK-EPOCH] ep={ep} "
            f"w_phys={w_phys_now:.3e} "
            f"lambda_well={float(cur_lambda):.3e} lambda_vaim={float(cur_lambda_vaim):.3e} "
            f"lambda_lat={float(lambda_lat):.3e} warm_lat_ep={int(warm_lat_ep)}",
            flush=True
        )

        print(
            f"[CONT@NONWELL] loss={cont_loss:.4f} "
            f"trace_pairs={cont_trace_pairs} line_pairs={cont_line_pairs} | "
            f"ncc(trace/line)={cont_trace_ncc:.4f}/{cont_line_ncc:.4f} "
            f"l1(trace/line)={cont_trace_l1:.3f}/{cont_line_l1:.3f}",
            flush=True
        )

        print(
            f"[{ep:03d}/{args.epochs}] "
            f"lat_tr={tr_lat:.4f} pairs_tr={tr_lat_pairs} | "
            f"w_phys={w_phys_now:.3e} "
            f"obj_tr={tr_loss:.4f} mse_tr={tr_mse:.4f} "
            f"attr_tr={tr_attr:.4f} vaim_tr={tr_vaim:.4f} recon_tr={tr_recon:.4f} klw_tr={tr_klw:.4f} "
            f"phys_tr={tr_phys:.4f} well_tr={well_tr_term:.4f} | "
            f"obj_va={va_loss:.4f} mse_va={va_mse:.4f} "
            f"attr_va={va_attr:.4f} vaim_va={va_vaim:.4f} recon_va={va_recon:.4f} klw_va={va_klw:.4f} "
            f"phys_va={va_phys:.4f} well_va={well_va_term:.4f} "
            f"lat_va={va_lat:.4f} pairs_va={va_lat_pairs} r2={va_r2:.4f} | "
            f"lr_main={lr_main:.2e} lr_phys={lr_phys:.2e} "
            f"tau=[{tr.get('tau_vp', float('nan')):.3f},{tr.get('tau_vs', float('nan')):.3f},{tr.get('tau_rhob', float('nan')):.3f}]",
            flush=True
        )

        # ✅ Early stopping / best selection: val_mse + val_r2
        #   规则：mse 明显更小 -> better
        #        mse 近似持平 -> r2 更大 -> better
        # --------------------------------------------
        val_mse = float(va.get("mse", 1e9))
        val_r2 = float(va.get("r2", float("-inf")))

        if blind_pseudo_test:
            # Fixed epoch count; PW3 is untouched until the final evaluation.
            # Save each epoch as the current candidate so the final checkpoint is
            # the pre-declared final epoch, not the best PW3 epoch.
            improved = True
            best_val_mse = float("nan")
            best_val_r2 = float("nan")
            best_epoch = ep
            bad_epochs = 0
        else:
            improved = False
            if val_mse < best_val_mse - mse_eps:
                improved = True
            elif abs(val_mse - best_val_mse) <= mse_eps and (val_r2 > best_val_r2 + r2_eps):
                improved = True

            if improved:
                best_val_mse = val_mse
                best_val_r2 = val_r2
                best_epoch = ep
                bad_epochs = 0

        if improved:
            os.makedirs(args.out, exist_ok=True)

            try:
                angle_degrees_ = list(angle_degrees)
            except Exception:
                angle_degrees_ = [5, 20, 35] if len(args.angles) == 3 else [15] * len(args.angles)

            is_learnable_phys = isinstance(physics_model, torch.nn.Module)

            if isinstance(model, torch.nn.DataParallel):
                wrapper = model.module
            else:
                wrapper = model

            inv_net = getattr(wrapper, "inv_net", wrapper)
            fwd_net = getattr(wrapper, "fwd_net", None)

            inv_state = inv_net.state_dict()
            fwd_state = fwd_net.state_dict() if fwd_net is not None else None

            ckpt = {
                "model_state": model.state_dict(),
                "inv_state": inv_state,
                "fwd_state": fwd_state,
                "optimizer_main_state": optimizer_main.state_dict(),
                "optimizer_phys_state": optimizer_phys.state_dict() if optimizer_phys is not None else None,
                "scheduler_state": scheduler_main.state_dict(),

                "input_shape": (len(args.angles), getattr(args, "line_ctx", 1), args.win),
                "hidden": args.hidden,
                "layers": args.num_layers,
                "bayes": args.bayes,
                "angles_idx": list(args.angles),
                "props_idx": list(args.props),
                "win": int(args.win),

                "X_mean_supervised": ds_all.X_mean,
                "X_std_supervised": ds_all.X_std,
                "Y_mean": ds_all.Y_mean,
                "Y_std": ds_all.Y_std,

                "temp_state": temp_scale.state_dict() if temp_scale is not None else None,

                "selection_protocol": {
                    "internal_holdout_line":args.internal_holdout_line,
                    "training_well_locations":[list(x) for x in sorted({tuple(map(int,samples_arr[i,:2])) for i in train_well_label_indices})],
                    "reserved_external_line":280 if args.internal_holdout_line is not None else None,
                    "training_only":args.training_only,
                    "well_channel_weights":list(args.well_channel_weights),
                    "strict_spatial_guard":args.strict_spatial_guard,
                    "training_well_physics_initialization":physics_initialization,
                },
                "epoch": ep,
                "best_val_mse": (None if blind_pseudo_test else float(best_val_mse)),
                "best_val_r2": (None if blind_pseudo_test else float(best_val_r2)),
                "train_history": train_hist,
                "val_history": val_hist,

                "physics": {
                    "learnable": is_learnable_phys,
                    "type": "aki_richards_adjacent_interface_ricker",
                    "angle_degrees": angle_degrees_,
                    "dominant_freq_hz": float(args.dominant_freq),
                    "wavelet_phase_deg": float(args.physics_phase_deg),
                    "wavelet_len_samples": int(args.physics_wavelet_len),
                    "valid_convolution_samples_per_window": int(args.win - args.physics_wavelet_len + 1),
                    "dt_seconds": float(args.dt),
                    "smooth_sigma_samples": float(args.physics_smooth_sigma),
                    "gain": torch.exp(torch.clamp(physics_model.log_gain.detach(), -2.0, 2.0)).cpu().tolist(),
                },
                "physics_state": physics_model.state_dict() if is_learnable_phys else None,

                "physics_config": {
                    "type": "aki_richards_adjacent_interface_ricker" if is_learnable_phys else "fixed",
                    "reflectivity_definition": "adjacent-sample relative contrasts normalized by arithmetic interface averages",
                    "wavelet_operator": "full-sequence mathematical convolution (kernel flipped for torch conv1d cross-correlation)",
                    "angles_idx": list(args.angles),
                    "angle_degrees": angle_degrees_,
                    "dominant_freq_hz": float(args.dominant_freq),
                    "wavelet_phase_deg": float(args.physics_phase_deg),
                    "wavelet_len_samples": int(args.physics_wavelet_len),
                    "dt_seconds": float(args.dt),
                    "smooth_sigma_samples": float(args.physics_smooth_sigma),
                    "physics_weight": float(args.physics_loss_weight),
                    "covariance_mode": str(args.covariance_mode),
                    "avo_relative_weight": float(args.avo_weight),
                    "low_frequency_relative_weight": float(args.prior_weight),
                    "low_frequency_cutoff_hz": float(args.lf_cut),
                    "well_supervision": f"{getattr(args,'_expected_train_wells',4)}_training_wells_with_nonwell_unlabeled_seismic",
                    "student_t_supervision_mask": "is_well_sample_only",
                    "nonwell_true_mod_usage": "not_used_in_student_t_or_low_frequency_supervision_or_label_normalization",
                    "training_batch_label_firewall": ("only_four_training_pseudo_well_locations_visible; "
                                                       "nonwell_and_PW3_labels_zeroed_until_post_training"
                                                       if blind_pseudo_test else "well_mask_supervision"),
                    "low_frequency_preprocessing": ("Gaussian trends built only on four training pseudo-well traces "
                                                     "during optimization; full-volume trends built after training "
                                                     "for final reporting only"
                                                     if blind_pseudo_test else "full-volume Gaussian low-pass labels"),
                    "holdout_well_protocol": ("PW3 excluded from train labels, Y normalization, low-frequency preprocessing, "
                                               "epoch validation, early stopping and checkpoint selection; evaluated once after training"
                                               if blind_pseudo_test else "standard validation protocol"),
                    "well_radius": int(args.well_radius),
                    "far_keep_ratio": float(args.far_keep_ratio),
                },
            }

            torch.save(ckpt, os.path.join(args.out, "best_bnn_with_physics.pt"))

            with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "best_val_mse": (None if blind_pseudo_test else float(best_val_mse)),
                    "best_val_r2": (None if blind_pseudo_test else float(best_val_r2)),
                    "best_epoch": int(best_epoch),
                    "final_epoch": int(ep),
                    "angles_idx": args.angles,
                    "props_idx": args.props,
                    "win": args.win,
                    "model": {
                        "hidden": args.hidden,
                        "layers": args.num_layers,
                        "bayes": args.bayes
                    },
                    "physics": {
                        "weight": float(
                            getattr(physics_loss_fn, "physics_weight", 0.0)) if physics_loss_fn is not None else 0.0,
                        "config": {
                            "learnable": is_learnable_phys,
                            "type": "aki_richards_adjacent_interface_ricker",
                            "angle_degrees": angle_degrees_,
                            "dominant_freq_hz": float(args.dominant_freq),
                            "wavelet_len_samples": int(args.physics_wavelet_len),
                            "dt_seconds": float(args.dt),
                            "smooth_sigma_samples": float(args.physics_smooth_sigma)
                        }
                    },
                    "uncertainty": {
                        "head": "softmax_gated_candidate_mean_fusion",
                        "likelihood": "single_joint_multivariate_student_t",
                        "scale_matrix": ("full_3x3_cholesky_scale_matrix" if args.covariance_mode == "full"
                                         else "diagonal_3x3_scale_matrix_ablation"),
                        "covariance": "nu_over_nu_minus_2_times_scale_matrix_for_nu_gt_2",
                        "mean_fusion": "softmax_gated_candidate_means_not_mixture_density",
                        "calibration": {
                            "weight_samples": int(args.cal_weight_samples),
                            "student_t_samples_per_weight": int(args.cal_t_samples),
                            "metrics": ["PICP", "MPIW", "joint_NLL_normalized", "joint_NLL_physical_units", "CRPS", "reliability_diagram"]
                        }
                    },
                    "blind_test_protocol": {
                        "enabled": bool(blind_pseudo_test),
                        "holdout_location": (list(map(int, args._pseudo_val_lt)) if blind_pseudo_test else None),
                        "training_supervised_well_locations": (len(train_well_label_indices) and int(len(set(
                            (int(samples_arr[i, 0]), int(samples_arr[i, 1])) for i in train_well_label_indices
                        ))) if blind_pseudo_test else None),
                        "pw3_labels_unlocked_after_training": bool(blind_pseudo_test and not args.training_only)
                    }
                }, f, ensure_ascii=False, indent=2)

        else:
            bad_epochs += 1

        # ==========================================================
        # ✅ last.pt 每个 epoch 都保存一次
        # 注意：这里和 if improved / else 同级，仍然在 for ep 循环里面
        # ==========================================================
        os.makedirs(args.out, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "epoch": int(ep),
                "best_val_mse": (None if blind_pseudo_test else float(best_val_mse)),
                "best_val_r2": (None if blind_pseudo_test else float(best_val_r2)),
                "best_epoch": int(best_epoch),
                "train_history": train_hist,
                "val_history": val_hist,
            },
            os.path.join(args.out, "last.pt")
        )

        if bad_epochs >= patience:
            print(f"[EARLY STOP] best_mse={best_val_mse:.6f}, best_r2={best_val_r2:.4f} @ ep={best_epoch}")
            break

    # ==========================================================
    # ✅ 训练循环结束后，再统一做最终绘图和评估
    # 注意：下面这些代码必须和 for ep 对齐，不能缩进在 for ep 里面
    # ==========================================================
    if blind_pseudo_test:
        print(f"训练完成。采用预先固定的 {args.epochs} epochs；PW3 未参与训练期验证/早停，"
              f"将在训练结束后进行一次独立测试。", flush=True)
    else:
        print(f"训练完成。最佳验证：MSE={best_val_mse:.6f}, R2={best_val_r2:.4f} (epoch={best_epoch})")

    if args.training_only:
        print("[TRAINING_ONLY_COMPLETE] final checkpoint saved; no external labels scored or unlocked",flush=True)
        return

    if blind_pseudo_test:
        # PW3 and non-training Mod labels are unlocked only after all optimizer
        # steps/checkpoint decisions are finished. This preprocessing is used only
        # for the final blind report/figures, never for gradients or model selection.
        ds_all.set_label_visibility(allowed_lt=None)
        ds_all.build_bandlimited_labels(
            allowed_lt=None, log_label="POST_TRAINING_FINAL_EVALUATION_ONLY"
        )
        print(
            "[BLIND-TEST][AUDIT] PW3 labels unlocked after fixed-epoch training; "
            "full-volume low-frequency trends are now built for final reporting only.",
            flush=True
        )

    plot_training_curves(train_hist, val_hist, args.out, beta_kl=args.beta_kl)

    # === 训练结束后，只出一次 vres/spectra/ncc ===
    if isinstance(model, torch.nn.DataParallel):
        wrapper = model.module
    else:
        wrapper = model

    core_inv = getattr(wrapper, "inv_net", wrapper)

    if len(ds_all._wells_set) > 0:
        l_test, t_test = next(iter(ds_all._wells_set))
    else:
        L, T = ds_all.stack.shape[:2]
        l_test, t_test = L // 2, T // 2

    run_eval_and_plots(
        model, ds_all, val_loader, device, args,
        temp_scale=temp_scale,
        train_indices=train_set.indices,
        val_indices=val_set.indices,
        cont_loader=cont_loader,
    )

    # Formal probabilistic calibration on PW3 after training; not used for gradient updates.
    try:
        evaluate_student_t_calibration(
            model=model, loader=val_loader, ds=ds_all, device=device, out_dir=args.out,
            nu=float(getattr(model, "student_df", args.student_df)),
            n_weight_samples=max(1, int(args.cal_weight_samples)),
            n_t_samples=max(1, int(args.cal_t_samples))
        )
    except Exception as e:
        print("[CALIBRATION][WARN] PW3 Student-t calibration failed:", repr(e), flush=True)

    # R3-7: fixed trained weights are tested at multiple SNRs only after training.
    if blind_pseudo_test:
        try:
            evaluate_fixed_model_noise_robustness(
                model=model, loader=val_loader, ds=ds_all, device=device, out_dir=args.out,
                snr_levels=(20, 15, 10), n_weight_samples=4, seed=args.seed + 2026
            )
        except Exception as e:
            print("[NOISE-ROBUSTNESS][WARN] fixed-model SNR evaluation failed:", repr(e), flush=True)

    # Curated manuscript-v1 figure directory is populated only after *all*
    # final blind-test predictions, physics/residual maps and calibration plots.
    export_manuscript_v1_figure_set(args.out)


def run_checkpoint_evaluation(argv=None):
    from pathlib import Path
    import argparse,hashlib,importlib.util,json,sys,time,types,os
    import numpy as np
    import scipy.io
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ROOT=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--mc',type=int,default=80)
    parser.add_argument('--t-samples',type=int,default=16)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--expected-epoch',type=int,default=60)
    parser.add_argument('--interval-calibration',type=Path,default=None,
                        help='frozen training-well OOF scale factors; raw arrays are also retained')
    parser.add_argument('--scores-only',action='store_true',help='Score PW3 and paired SNRs without recomputing the full section')
    args=parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=True)
    src=sys.modules[__name__]

    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    ckpt_path=args.run_dir/'output/best_bnn_with_physics.pt'
    ckpt=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    assert int(ckpt['epoch'])==args.expected_epoch, f"Expected epoch {args.expected_epoch}, got {ckpt['epoch']}"
    config=json.loads((args.run_dir/'effective_run_config.json').read_text())
    argv=config['effective_argv']
    def option(name,default,cast=float):return cast(argv[argv.index(name)+1]) if name in argv else default
    win=int(ckpt['win']);context=option('--line_ctx',11,int)
    components=option('--n_comp',3,int);nu=option('--student_df',6.)
    mean_x=np.asarray(ckpt['X_mean_supervised'],dtype=np.float32)
    std_x=np.asarray(ckpt['X_std_supervised'],dtype=np.float32)
    mean_y=np.asarray(ckpt['Y_mean'],dtype=np.float32)
    std_y=np.asarray(ckpt['Y_std'],dtype=np.float32)
    assert np.all(std_x>0) and np.all(std_y>0)
    channels=int(ckpt['inv_state']['encoder.conv1.weight'].shape[1])
    assert channels==7 and '--use_time_position' in argv
    src.COVARIANCE_MODE=str(ckpt['physics_config']['covariance_mode'])
    net=src.AttrNet25D(n_angles=3,win=win,line_ctx=context,in_ch=channels,
        feat_dim=int(ckpt['hidden']),hidden=int(ckpt['hidden']),bayes=True,n_comp=components).to(device)
    net.load_state_dict(ckpt['inv_state'],strict=True)
    physics_config=ckpt['physics']
    physics=src.AkiRichardsRickerPhysics(physics_config['angle_degrees'],
        dominant_freq=physics_config['dominant_freq_hz'],dt=physics_config['dt_seconds'],
        wavelet_len=physics_config['wavelet_len_samples'],smooth_sigma=physics_config['smooth_sigma_samples'],
        wavelet_phase_deg=physics_config['wavelet_phase_deg']).to(device)
    physics.load_state_dict(ckpt['physics_state'],strict=True)
    ym=torch.as_tensor(mean_y,device=device);ys=torch.as_tensor(std_y,device=device)
    wrapper=src.BNNVAIMPhysics(net,physics,denormalize_fn=lambda x:x*ys+ym,
        n_angles=3,win=win,x_mean=mean_x,x_std=std_x).to(device)
    wrapper.load_state_dict(ckpt['model_state'],strict=True)
    wrapper.student_df=nu;wrapper.eval();net.eval()
    assert not any(isinstance(m,(torch.nn.Dropout,torch.nn.BatchNorm1d,torch.nn.BatchNorm2d)) for m in net.encoder.modules()), 'Encoder caching requires deterministic encoder'

    stack,key=src.load_4d(str(args.data_dir/'marmousi2_crop_stack4d_35hz.mat'))
    mod,_=src.load_4d(str(args.data_dir/'marmousi2_crop_mod4d.mat'))
    half=win//2;taus=np.arange(half,stack.shape[-1]-half,dtype=int)
    lines=np.arange(stack.shape[0]);N=len(taus);total=len(lines)*N
    ds=types.SimpleNamespace(stack=stack,mod=mod,L=stack.shape[0],T=stack.shape[1],A=3,N=stack.shape[-1],
        win=win,line_ctx=context,angles_idx=(0,1,2),props_idx=(0,1,2),add_line_diff=True,
        add_time_position=True,X_mean=mean_x,X_std=std_x,Y_mean=mean_y,Y_std=std_y,
        time_stride=1,denormalize_y=lambda y:y*torch.as_tensor(std_y,device=y.device)+torch.as_tensor(mean_y,device=y.device))
    ds._get_x_patch_25d=types.MethodType(src.VolumeWindowDataset._get_x_patch_25d,ds)
    def normalized_patch(l,tau):
        x=ds._get_x_patch_25d(int(l),0,int(tau))
        if mean_x.ndim==1:x=(x-mean_x[:,None,None])/std_x[:,None,None]
        else:x=(x-mean_x[:,None,:])/std_x[:,None,:]
        return x.astype(np.float32)

    def tensor_hash(state):
        h=hashlib.sha256()
        for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before_hash=tensor_hash(wrapper.state_dict())
    manifest={'checkpoint':str(ckpt_path),'checkpoint_epoch':int(ckpt['epoch']),
        'checkpoint_sha256':hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        'original_source_sha256':config['source_sha256'],
        'evaluation_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'model_state_hash_before':before_hash,'strict_inv_and_full_model_load':True,
        'training_performed':False,'device':str(device),'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'batch':args.batch,'weight_samples':args.mc,'student_t_samples_per_weight':args.t_samples,
        'student_df':nu,'input_channels':channels,'line_context':context,'window':win,
        'grid':[len(lines),N,3],'time_sample_range':[int(taus[0]),int(taus[-1])],
        'replay_implementation':'integrated evaluation-only entry; training functions unchanged',
        'intervals':'raw posterior predictive Student-t ensemble; sample in normalized units then transform complete draw to physical units; no held-out tuning; no spatial smoothing',
        'section_estimator':'prediction at center of each valid input window; full trained 11-trace context; no artificial edge extrapolation',
        'encoder_cache':'deterministic encoder computed once per batch; Bayesian head resampled each draw'}

    @torch.inference_mode()
    def smoke():
        X=torch.from_numpy(np.stack([normalized_patch(280,672),normalized_patch(89,672)])).to(device)
        torch.manual_seed(123);torch.cuda.manual_seed_all(123)
        full=wrapper(X,return_kl=False)
        torch.manual_seed(123);torch.cuda.manual_seed_all(123)
        h=net.encoder(X);fast=net.head(h,return_kl=False)
        errors={'mean':float((full[0]-fast[0]).abs().max()),'cholesky':float((full[1]-fast[1]).abs().max())}
        assert all(v<1e-5 for v in errors.values()),errors
        # The shared patch builder returns exactly the trained seven-channel feature.
        X2,*_=src._build_windows_25d(ds,280,0,[672])
        assert torch.equal(X[0].cpu(),X2[0])
        # None means no clipping; sample in normalized units and transform ALL components.
        mu=fast[0][:,half];L=src.build_scale_tril_3x3(fast[1][:,half].unsqueeze(1)).squeeze(1)
        s=src.sample_multivariate_student_t(mu,L,nu,32,max_scale=None,max_mahalanobis_scale=None)
        physical=s*ys+ym
        assert torch.isfinite(physical).all()
        # Confirm covariance follows the same physical-unit transformation as samples.
        cov_n=src.scale_tril_to_cov(L,nu)
        cov_phys=cov_n*ys.view(1,3,1)*ys.view(1,1,3)
        assert torch.isfinite(cov_phys).all()
        manifest['smoke']={'cached_encoder_max_error':errors,'feature_parity':True,'finite_physical_student_t_samples':True}
        (args.output/'restoration_check.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        print('[RESTORED]',json.dumps(manifest),flush=True)
    smoke()
    if args.smoke:return

    class HeldOut(torch.utils.data.Dataset):
        def __len__(self):return N
        def __getitem__(self,i):
            tau=int(taus[i]);X=torch.from_numpy(normalized_patch(280,tau))
            y=torch.from_numpy(((mod[280,0,:,tau-half:tau+half+1].T-mean_y)/std_y).copy())
            return X,y,y,(280,0,tau,True)
    if args.scores_only:
        loader_score=torch.utils.data.DataLoader(HeldOut(),batch_size=32,shuffle=False,collate_fn=src._collate)
        score_started=time.monotonic()
        torch.manual_seed(2068);torch.cuda.manual_seed_all(2068)
        src.evaluate_student_t_calibration(wrapper,loader_score,ds,device,str(args.output),
            nu=nu,n_weight_samples=args.mc,n_t_samples=args.t_samples,save_pdf=False)
        src.evaluate_fixed_model_noise_robustness(wrapper,loader_score,ds,device,str(args.output),
            snr_levels=(None,20,15,10),n_weight_samples=args.mc,seed=2068)
        after_hash=tensor_hash(wrapper.state_dict())
        assert before_hash==after_hash,'Evaluation changed model tensors'
        manifest.update(completed=True,mode='scores_only',model_state_hash_after=after_hash,
            model_state_unchanged=True,elapsed_seconds=time.monotonic()-score_started)
        (args.output/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
        print('[SCORES_COMPLETE]',json.dumps(manifest),flush=True)
        return



    class Inputs(torch.utils.data.Dataset):
        def __len__(self):return total
        def __getitem__(self,i):return torch.from_numpy(normalized_patch(i//N,taus[i%N]))

    names=['mean','mu_p5','mu_p50','mu_p95','p5','p50','p95','total_std']
    arrays={name:np.empty((total,3),dtype=np.float32) for name in names}
    cloud=[];cloud_truth=[];started=time.monotonic();offset=0
    loader=torch.utils.data.DataLoader(Inputs(),batch_size=args.batch,shuffle=False,num_workers=0,pin_memory=(device.type=='cuda'))
    with torch.inference_mode():
     for batch_i,Xcpu in enumerate(loader):
        X=Xcpu.to(device,non_blocking=True);B=len(X)
        # Each batch has its own reproducible weight/noise ensemble, without sharing
        # any RNG or learned state with the original still-running evaluation process.
        torch.manual_seed(42000+offset);torch.cuda.manual_seed_all(42000+offset)
        h=net.encoder(X);mus=[];Ls=[]
        for draw in range(args.mc):
            mu,chol,*_=net.head(h,return_kl=False)
            # Keep only center predictions on GPU; transfer once per batch, not
            # once per weight draw. clone avoids retaining full-window storage.
            mus.append(mu[:,half].clone())
            L=src.build_scale_tril_3x3(chol[:,half].unsqueeze(1)).squeeze(1)
            Ls.append(L)
        mus=torch.stack(mus).cpu().numpy();Ls=torch.stack(Ls).cpu().numpy()
        physical_mu=mus*std_y+mean_y
        arrays['mean'][offset:offset+B]=physical_mu.mean(axis=0)
        q=np.quantile(physical_mu,[.05,.5,.95],axis=0)
        for i,name in enumerate(['mu_p5','mu_p50','mu_p95']):arrays[name][offset:offset+B]=q[i]
        rng=np.random.default_rng(142000+offset)
        z=rng.standard_normal((args.mc,args.t_samples,B,3),dtype=np.float32)
        u=rng.gamma(nu/2.,2.,size=(args.mc,args.t_samples,B,1)).astype(np.float32)
        radial=np.sqrt(nu/(u+1e-12))
        draws_n=mus[:,None]+np.einsum('mbij,msbj->msbi',Ls,z,optimize=True)*radial
        draws=(draws_n*std_y+mean_y).reshape(args.mc*args.t_samples,B,3)
        q=np.quantile(draws,[.05,.5,.95],axis=0)
        for i,name in enumerate(['p5','p50','p95']):arrays[name][offset:offset+B]=q[i]
        scale_diag=(Ls**2).sum(axis=-1)
        var_n=(nu/(nu-2.))*scale_diag.mean(axis=0)+mus.var(axis=0)
        arrays['total_std'][offset:offset+B]=np.sqrt(var_n)*std_y
        if sum(len(c) for c in cloud)<10000:
            take=min(B,10000-sum(len(c) for c in cloud));cloud.append(draws[0,:take].copy())
            ids=np.arange(offset,offset+take);cloud_truth.append(mod[ids//N,0,:,taus[ids%N]])
        offset+=B
        if batch_i%20==0 or offset==total:
            elapsed=time.monotonic()-started;eta=elapsed*(total-offset)/max(1,offset)
            progress={'completed_points':offset,'total_points':total,'percent':100.*offset/total,'elapsed_seconds':elapsed,'eta_seconds':eta,'peak_gpu_memory_MiB':torch.cuda.max_memory_allocated()/2**20}
            (args.output/'progress.json').write_text(json.dumps(progress,indent=2))
            print('[INFERENCE]',json.dumps(progress),flush=True)
        del X,h,mu,chol,L,mus,Ls,draws,draws_n,z,u

    truth=mod[:,0,:,taus].transpose(1,2,0) if False else np.transpose(mod[:,0,:,:][:,:,taus],(0,2,1))
    for name in names:
        assert np.isfinite(arrays[name]).all(),name
        arrays[name]=arrays[name].reshape(len(lines),N,3)
    assert np.all(arrays['p5']<=arrays['p50']) and np.all(arrays['p50']<=arrays['p95'])
    metrics={}
    for j,label in enumerate(['Vp','Vs','density']):
        residual=arrays['mean'][...,j]-truth[...,j]
        metrics[label]={'RMSE':float(np.sqrt(np.mean(residual**2))),'MAE':float(np.abs(residual).mean()),'R2':float(1.-np.sum(residual**2)/np.sum((truth[...,j]-truth[...,j].mean())**2)),'r':float(np.corrcoef(truth[...,j].ravel(),arrays['mean'][...,j].ravel())[0,1]),'min':float(arrays['mean'][...,j].min()),'max':float(arrays['mean'][...,j].max())}
    np.savez_compressed(args.output/'fullgrid_predictions.npz',**arrays,truth=truth,line_indices=lines,time_sample_indices=taus)
    (args.output/'section_metrics.json').write_text(json.dumps(metrics,indent=2))
    np.save(args.output/'jointGlobal_repaired_pred_samples.npy',np.concatenate(cloud))
    np.save(args.output/'jointGlobal_repaired_true_samples.npy',np.concatenate(cloud_truth))
    print('[SAVE] fullgrid_predictions.npz',flush=True)

    extent=[11.3,11.3+(len(lines)-1)*.01,float(taus[-1]),float(taus[0])]
    labels=[r'$V_p$ (m/s)',r'$V_s$ (m/s)',r'$\rho$ (g/cm$^3$)']
    def section(name,data,limits=None,residual=False):
        fig,axs=plt.subplots(3,1,figsize=(9,10),sharex=True,constrained_layout=True)
        for j,ax in enumerate(axs):
            imdata=data[...,j].T
            if residual:
                limit=float(np.quantile(np.abs(imdata),.98));vmin,vmax=-limit,limit
            elif limits is not None:vmin,vmax=limits[j]
            else:vmin,vmax=np.quantile(imdata,[.02,.98])
            image=ax.imshow(imdata,extent=extent,aspect='auto',origin='upper',cmap='RdBu_r' if residual else 'turbo',vmin=vmin,vmax=vmax,interpolation='nearest')
            ax.set_title(labels[j]);ax.set_ylabel('Time (ms)');fig.colorbar(image,ax=ax,pad=.02)
        axs[-1].set_xlabel('Distance (km)');fig.savefig(args.output/name,dpi=200);plt.close(fig);print('[SAVE]',name,flush=True)
    limits=[np.quantile(np.concatenate([truth[...,j].ravel(),arrays['mean'][...,j].ravel()]),[.02,.98]) for j in range(3)]
    section('fig9_fullcrop_pred_mean.png',arrays['mean'],limits)
    section('fig10_fullcrop_true.png',truth,limits)
    section('fig9_fullcrop_residual.png',arrays['mean']-truth,residual=True)
    section('fig9_fullcrop_pred_median.png',arrays['p50'],limits)
    section('fig10_prediction_interval_width.png',arrays['p95']-arrays['p5'])
    def quantiles(name,keys):
        fig,axs=plt.subplots(3,3,figsize=(15,10),sharex=True,sharey=True,constrained_layout=True)
        for row in range(3):
            lo=float(np.quantile(arrays[keys[0]][...,row],.02));hi=float(np.quantile(arrays[keys[2]][...,row],.98))
            for col,key in enumerate(keys):
                ax=axs[row,col];im=ax.imshow(arrays[key][...,row].T,extent=extent,aspect='auto',origin='upper',cmap='turbo',vmin=lo,vmax=hi,interpolation='nearest')
                ax.set_title(labels[row]+' / '+['P5','P50','P95'][col])
                if col==0:ax.set_ylabel('Time (ms)')
                if row==2:ax.set_xlabel('Distance (km)')
            fig.colorbar(im,ax=list(axs[row]),pad=.015,shrink=.92)
        fig.savefig(args.output/name,dpi=200);plt.close(fig);print('[SAVE]',name,flush=True)
    quantiles('fig10_fullcrop_predDist_P5_P50_P95.png',['p5','p50','p95'])
    quantiles('fig10_fullcrop_muOnly_P5_P50_P95.png',['mu_p5','mu_p50','mu_p95'])
    if args.interval_calibration is not None:
        frozen=json.loads(args.interval_calibration.read_text())
        factors=np.asarray(frozen['scale_factors'],dtype=np.float32).reshape(1,1,3)
        assert np.isfinite(factors).all() and np.all(factors>=1)
        assert frozen['fit_well_lines']==[89,179,380,470] and frozen['external_line_used']==False
        raw_arrays=arrays
        arrays=dict(raw_arrays)
        for key in ('p5','p50','p95'):
            arrays[key]=raw_arrays['mean']+factors*(raw_arrays[key]-raw_arrays['mean'])
        arrays['total_std']=raw_arrays['total_std']*factors
        np.savez_compressed(args.output/'fullgrid_predictions_calibrated.npz',**arrays,truth=truth,line_indices=lines,time_sample_indices=taus)
        quantiles('fig10_fullcrop_calibrated_P5_P50_P95.png',['p5','p50','p95'])
        section('fig10_calibrated_interval_width.png',arrays['p95']-arrays['p5'])
        report={'scale_factors':factors.reshape(3).tolist(),'fit_source':str(args.interval_calibration),'raw_and_calibrated':{}}
        for j,name in enumerate(('Vp','Vs','density')):
            y=truth[280,:,j]
            report['raw_and_calibrated'][name]={
                'raw_PICP90':float(((y>=raw_arrays['p5'][280,:,j])&(y<=raw_arrays['p95'][280,:,j])).mean()),
                'calibrated_PICP90':float(((y>=arrays['p5'][280,:,j])&(y<=arrays['p95'][280,:,j])).mean()),
                'raw_MPIW90':float((raw_arrays['p95'][280,:,j]-raw_arrays['p5'][280,:,j]).mean()),
                'calibrated_MPIW90':float((arrays['p95'][280,:,j]-arrays['p5'][280,:,j]).mean())}
        (args.output/'frozen_interval_calibration_result.json').write_text(json.dumps(report,indent=2))
        arrays=raw_arrays
    for l,name in [(280,'PW3'),(89,'training_PW1')]:
        fig,axs=plt.subplots(1,3,figsize=(11,8),sharey=True,constrained_layout=True)
        for j,ax in enumerate(axs):
            ax.plot(truth[l,:,j],taus,'k',lw=.9,label='Reference')
            ax.plot(arrays['mean'][l,:,j],taus,color='crimson',lw=.9,label='Predictive mean')
            ax.fill_betweenx(taus,arrays['p5'][l,:,j],arrays['p95'][l,:,j],color='gray',alpha=.3,label='P5-P95')
            ax.set_xlabel(labels[j]);ax.grid(alpha=.15)
        axs[0].set_ylim(taus[-1],taus[0]);axs[0].set_ylabel('Time (ms)');axs[0].legend(fontsize=8)
        fig.savefig(args.output/f'{name}_profile_with_raw_P5_P95.png',dpi=200);plt.close(fig)

    # Small fixed-weight noise test reuses the restored full model and corrected 7-channel builder.
    class HeldOut(torch.utils.data.Dataset):
        def __len__(self):return N
        def __getitem__(self,i):
            tau=int(taus[i]);X=torch.from_numpy(normalized_patch(280,tau))
            y=torch.from_numpy(((mod[280,0,:,tau-half:tau+half+1].T-mean_y)/std_y).copy())
            return X,y,y,(280,0,tau,True)
    noise_loader=torch.utils.data.DataLoader(HeldOut(),batch_size=32,shuffle=False,collate_fn=src._collate)
    src.evaluate_fixed_model_noise_robustness(wrapper,noise_loader,ds,device,str(args.output),n_weight_samples=4,seed=2068)
    after_hash=tensor_hash(wrapper.state_dict())
    assert before_hash==after_hash,'Evaluation must not change trained tensors'
    manifest.update(model_state_hash_after=after_hash,model_state_unchanged=True,completed=True,
        elapsed_seconds=time.monotonic()-started,metrics=metrics,
        outputs=[p.name for p in args.output.iterdir() if p.is_file()])
    (args.output/'evaluation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('[COMPLETE]',json.dumps({'elapsed_seconds':manifest['elapsed_seconds'],'outputs':manifest['outputs']}),flush=True)


