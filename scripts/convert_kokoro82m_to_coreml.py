#!/usr/bin/env python3
"""Convert hexgrad/Kokoro-82M to Core ML (.mlpackage) for iOS Swift apps.

This exporter converts only the model runtime (token IDs + style embedding -> audio).
It does not include text/phoneme pipeline code.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F
from kokoro.custom_stft import CustomSTFT
from kokoro.istftnet import AdainResBlk1d, Decoder, Generator, SineGen, SourceModuleHnNSF
from kokoro.model import KModel
from kokoro.modules import AdaLayerNorm, DurationEncoder, TextEncoder

SAMPLES_PER_DURATION_STEP = 600


# ---------------------------------------------------------------------------
# FIX 1: Deterministic Gaussian noise via Box-Muller transform
# ---------------------------------------------------------------------------
# The original patches used frac(sin(...)*43758) which produces UNIFORM noise
# in [0,1]. The original model uses torch.randn (GAUSSIAN). Uniform noise has
# the wrong spectral shape for a vocoder excitation signal, contributing to
# metallic / buzzy timbre. Box-Muller converts two uniform samples → Gaussian.
# ---------------------------------------------------------------------------

def _box_muller(u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
    """Convert two independent Uniform(0,1) tensors to a standard Normal tensor."""
    # Clamp to avoid log(0) and tan(0/pi)
    u1 = torch.clamp(u1, min=1e-7, max=1.0 - 1e-7)
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * 3.141592653589793 * u2)


def _deterministic_uniform_pair(seed_a, seed_b, shape_hint_a, shape_hint_b):
    """Generate two deterministic uniform tensors from positional indices.

    Uses two different hash-like constants to produce independent streams.
    Returns u1, u2 each in (0, 1).
    """
    u1 = torch.frac(
        torch.sin(
            (seed_a + 1.0) * 12.9898 + (seed_b + 1.0) * 78.233
        )
        * 43758.5453
    )
    u2 = torch.frac(
        torch.sin(
            (seed_a + 1.0) * 53.1215 + (seed_b + 1.0) * 94.673
        )
        * 28461.2158
    )
    return u1, u2


# ---------------------------------------------------------------------------
# FIX 2: Correct CustomSTFT.inverse with one-sided doubling + COLA norm
# ---------------------------------------------------------------------------
# The stock CustomSTFT.inverse is self-described as "approximate" — it omits
# the 2× scaling on bins 1…N/2-1 that a one-sided spectrum requires, AND
# skips the overlap-add window normalization (dividing by Σ w²).  Together
# these destroy magnitude accuracy and introduce amplitude ripple, which the
# ear hears as a gravelly, distorted timbre.
# ---------------------------------------------------------------------------

def _patched_custom_stft_inverse(self, magnitude, phase, length=None):
    """Corrected iSTFT: one-sided doubling + COLA window normalization."""
    real_part = magnitude * torch.cos(phase)   # (B, freq_bins, frames)
    imag_part = magnitude * torch.sin(phase)   # (B, freq_bins, frames)

    # ---- One-sided spectrum scaling ----
    # Bins 1 … N/2-1 represent BOTH positive and negative frequencies.
    # We must double their contribution; DC (bin 0) and Nyquist (bin N/2)
    # appear only once.
    onesided_scale = torch.ones(
        1, self.freq_bins, 1, device=real_part.device, dtype=real_part.dtype
    )
    onesided_scale[:, 1:-1, :] = 2.0
    real_part = real_part * onesided_scale
    imag_part = imag_part * onesided_scale

    # ---- Inverse DFT + synthesis window + overlap-add via conv_transpose ----
    # weight_backward_{real,imag} already encode  cos/sin(…) * window / N
    real_rec = F.conv_transpose1d(
        real_part, self.weight_backward_real, bias=None,
        stride=self.hop_length, padding=0,
    )
    imag_rec = F.conv_transpose1d(
        imag_part, self.weight_backward_imag, bias=None,
        stride=self.hop_length, padding=0,
    )
    waveform = real_rec - imag_rec                       # (B, 1, T_full)

    # ---- COLA window normalization (scalar) ----
    # For Hann window with hop = n_fft/4 (75% overlap), the sum of squared
    # windows is exactly 1.5 at every sample in steady state.
    # Using a scalar instead of a dynamic conv_transpose1d avoids a CoreML
    # miscompilation that corrupts the waveform (correlation drops to ~0.59).
    waveform = waveform * (2.0 / 3.0)  # == 1 / 1.5

    # ---- Remove centre padding ----
    if self.center:
        pad_len = self.n_fft // 2
        waveform = waveform[..., pad_len:-pad_len]

    if length is not None:
        waveform = waveform[..., :length]

    return waveform


# ---------------------------------------------------------------------------
# Split bidirectional LSTM into forward + backward unidirectional LSTMs
# ---------------------------------------------------------------------------
# The original Kokoro model uses pack_padded_sequence to prevent backward
# LSTM contamination from padding tokens.  Since pack_padded_sequence can't
# be traced by torch.jit.trace, we split each bidir LSTM into separate
# forward/backward unidirectional LSTMs.  The backward pass reverses only
# valid tokens (using text_length), runs them through the backward weights,
# then un-reverses — exactly replicating pack_padded_sequence behavior
# without any un-traceable ops.
# ---------------------------------------------------------------------------


def make_split_bidir_lstms(bidir_lstm: torch.nn.LSTM):
    """Create forward and backward unidirectional LSTMs from a bidirectional LSTM.

    Copies weights exactly.  Supports single-layer batch_first LSTMs only
    (which is all Kokoro-82M uses on the seq_len dimension).
    """
    assert bidir_lstm.bidirectional, "Expected bidirectional LSTM"
    assert bidir_lstm.num_layers == 1, "Only single-layer bidir LSTMs supported"

    fwd = torch.nn.LSTM(
        bidir_lstm.input_size, bidir_lstm.hidden_size, 1,
        batch_first=bidir_lstm.batch_first, bidirectional=False,
    )
    bwd = torch.nn.LSTM(
        bidir_lstm.input_size, bidir_lstm.hidden_size, 1,
        batch_first=bidir_lstm.batch_first, bidirectional=False,
    )

    with torch.no_grad():
        fwd.weight_ih_l0.copy_(bidir_lstm.weight_ih_l0)
        fwd.weight_hh_l0.copy_(bidir_lstm.weight_hh_l0)
        fwd.bias_ih_l0.copy_(bidir_lstm.bias_ih_l0)
        fwd.bias_hh_l0.copy_(bidir_lstm.bias_hh_l0)

        bwd.weight_ih_l0.copy_(bidir_lstm.weight_ih_l0_reverse)
        bwd.weight_hh_l0.copy_(bidir_lstm.weight_hh_l0_reverse)
        bwd.bias_ih_l0.copy_(bidir_lstm.bias_ih_l0_reverse)
        bwd.bias_hh_l0.copy_(bidir_lstm.bias_hh_l0_reverse)

    fwd.eval()
    bwd.eval()
    return fwd, bwd


def run_split_bidir_lstm(fwd_lstm, bwd_lstm, x, text_length):
    """Run split bidir LSTM with proper backward pass.

    Reverses only valid tokens for the backward LSTM (replicates
    pack_padded_sequence behavior), avoiding contamination from padding zeros.

    Args:
        fwd_lstm: Forward unidirectional LSTM.
        bwd_lstm: Backward unidirectional LSTM (uses reverse weights).
        x: [1, seq_len, features] batch_first input.
        text_length: [1] int tensor — valid token count.

    Returns:
        h: [1, seq_len, 2*hidden_size] concatenated forward + backward output.
    """
    seq_len = x.shape[1]
    tl = text_length.reshape(-1)[0]

    # Forward pass — padding only trails, doesn't affect forward LSTM output
    fwd_lstm.flatten_parameters()
    h_fwd, _ = fwd_lstm(x)

    # Backward pass — reverse valid tokens to front, run as forward, un-reverse
    positions = torch.arange(seq_len, device=x.device)
    reversed_idx = torch.where(
        positions < tl,
        tl - 1 - positions,
        torch.zeros_like(positions),
    )

    x_rev = x[:, reversed_idx, :]
    pad_mask = (positions >= tl).unsqueeze(0).unsqueeze(-1)
    x_rev = x_rev.masked_fill(pad_mask, 0.0)

    bwd_lstm.flatten_parameters()
    h_bwd_rev, _ = bwd_lstm(x_rev)

    h_bwd = h_bwd_rev[:, reversed_idx, :]
    h_bwd = h_bwd.masked_fill(pad_mask, 0.0)

    return torch.cat([h_fwd, h_bwd], dim=-1)


def prepare_split_bidir_lstms(model) -> None:
    """Create split bidir LSTMs for all seq_len-dimension bidirectional LSTMs.

    Must be called after model loading, before tracing.  Attaches _fwd_lstm
    and _bwd_lstm attributes to each module whose bidir LSTM needs splitting.

    NOTE: ProsodyPredictor.shared IS also split here.  Although the original
    model doesn't use pack_padded_sequence for it, the original F0Ntrain
    receives `en` with exactly `actual_time` columns (no padding).  In our
    wrapper, `en` is padded to max_align_frames with zeros, and the bidir
    shared LSTM's backward pass accumulates bias through those zeros,
    contaminating the valid-frame F0/N predictions.
    """
    # TextEncoder.lstm
    te = model.text_encoder
    te._fwd_lstm, te._bwd_lstm = make_split_bidir_lstms(te.lstm)

    # ProsodyPredictor.lstm (duration prediction)
    pp = model.predictor
    pp._lstm_fwd, pp._lstm_bwd = make_split_bidir_lstms(pp.lstm)

    # ProsodyPredictor.shared (F0/N prediction, operates on align frames)
    pp._shared_fwd, pp._shared_bwd = make_split_bidir_lstms(pp.shared)

    # DurationEncoder LSTM blocks (inside ProsodyPredictor.text_encoder)
    de = pp.text_encoder
    for block in de.lstms:
        if isinstance(block, torch.nn.LSTM):
            block._fwd_lstm, block._bwd_lstm = make_split_bidir_lstms(block)


# ---------------------------------------------------------------------------
# Monkey-patches applied before tracing
# ---------------------------------------------------------------------------

def apply_export_patches() -> None:
    """Patch model ops that fail or degrade Core ML conversion.

    These are export-time compatibility patches only. They keep the same I/O
    contract but make the graph converter-friendly.
    """

    # ------------------------------------------------------------------
    # NOTE: CustomSTFT.inverse is intentionally NOT patched.
    # The model was trained with the original approximate iSTFT. Patching
    # it with "corrected" one-sided doubling + COLA changes the audio
    # output, producing a mismatch vs the unpatched PyTorch model.
    # The original CustomSTFT.inverse converts to CoreML without issues.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # AdainResBlk1d: replace rsqrt(tensor(2)) with a float constant
    # (avoids a scalar-tensor op that some CoreML converters mishandle)
    # ------------------------------------------------------------------
    def patched_adain_resblk_forward(self, x, s):
        out = self._residual(x, s)
        out = (out + self._shortcut(x)) * 0.7071067811865476
        return out

    # ------------------------------------------------------------------
    # SineGen._f02sine  — deterministic phase offsets (no torch.rand)
    # ------------------------------------------------------------------
    def patched_f02sine(self, f0_values):
        # FIX 4: torch.remainder → x - floor(x) (CoreML miscompiles remainder)
        normalized = f0_values / self.sampling_rate
        rad_values = normalized - torch.floor(normalized)
        # Deterministic harmonic phase offsets
        batch_idx = torch.arange(
            f0_values.shape[0], device=f0_values.device, dtype=f0_values.dtype,
        ).view(-1, 1)
        harm_idx = torch.arange(
            f0_values.shape[2], device=f0_values.device, dtype=f0_values.dtype,
        ).view(1, -1)
        u1, u2 = _deterministic_uniform_pair(batch_idx, harm_idx, None, None)
        rand_ini = torch.frac(u1)
        rand_ini[:, 0] = 0.0
        rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
        if not self.flag_for_pulse:
            # Manual linear interpolation (align_corners=False grid).
            # coremltools rejects F.interpolate(mode="linear") with both:
            #   - size=dynamic (rank error)
            #   - scale_factor=fractional (float output size error)
            #   - align_corners=True (wrong grid, corr drops to 0.27)
            # So we implement the interpolation manually using basic tensor ops.
            #
            # CRITICAL: Use cumsum(ones_like(tensor)) instead of arange(shape)
            # to create index sequences. coremltools constant-folds aten::size
            # operations, baking arange lengths to trace-time values. ones_like
            # preserves the dynamic tensor shape through MIL conversion, so the
            # interpolation works correctly for any input length at runtime.
            scale = int(self.upsample_scale)
            rv_t = rad_values.transpose(1, 2)       # [B, C, T]

            # Dynamic index sequences (shape-independent — no aten::size)
            idx_T = torch.cumsum(torch.ones_like(rv_t[0, 0, :]), dim=0) - 1.0  # [0..T-1]
            # Use (scale-1)::scale stride to get exactly floor(T/scale) elements
            # (::scale would give ceil(T/scale) which is wrong)
            n_ref = rv_t[:, :, scale - 1::scale]    # [B, C, N] where N = floor(T/scale)
            idx_N = torch.cumsum(torch.ones_like(n_ref[0, 0, :]), dim=0) - 1.0  # [0..N-1]

            # Pad rv_t by 1 for safe right-neighbor indexing in downsample
            rv_t_pad = F.pad(rv_t, (0, 1), mode='replicate')  # [B, C, T+1]

            # --- Downsample: T -> N (align_corners=False grid) ---
            # src_pos(i) = (i + 0.5) * T / N - 0.5 = i * scale + (scale - 1) / 2
            half = (float(scale) - 1.0) / 2.0
            pos_down = idx_N * float(scale) + half
            left_d = pos_down.long()
            right_d = left_d + 1
            alpha_d = (pos_down - left_d.float()).unsqueeze(0).unsqueeze(0)
            down = rv_t_pad[:, :, left_d] + alpha_d * (rv_t_pad[:, :, right_d] - rv_t_pad[:, :, left_d])

            # FIX 5: Precision-optimized phase computation.
            # CoreML's cumsum accumulates slightly different float32 rounding
            # than PyTorch. The error grows with sequence length and gets
            # multiplied by 2π×scale (≈1885), causing downstream STFT atan2()
            # to amplify tiny differences into ±2π phase wraps.
            #
            # Two mitigations applied:
            # (a) Delay `× scale` until AFTER interpolation. Linear interp
            #     commutes with scalar multiplication: scale*lerp(a,b,t) =
            #     lerp(scale*a, scale*b, t). But interpolating smaller values
            #     (max ~7 vs ~2100) keeps float32 precision 300× higher.
            # (b) Wrap to [0, 2π) before sin() so CoreML's sin() doesn't lose
            #     precision on large arguments.
            TWO_PI = 2.0 * 3.141592653589793
            phase = torch.cumsum(down.transpose(1, 2), dim=1) * TWO_PI
            # Keep values small for interpolation — DON'T multiply by scale yet
            phase_t = phase.transpose(1, 2)  # [B, C, N]
            # Pad by 2: when T % scale != 0, upsample positions can reach N+1
            phase_t_pad = F.pad(phase_t, (0, 2), mode='replicate')  # [B, C, N+2]

            # --- Upsample: N -> T (align_corners=False grid) ---
            # src_pos(i) = (i + 0.5) * N / T - 0.5 = (i + 0.5) / scale - 0.5
            pos_up = (idx_T + 0.5) / float(scale) - 0.5
            pos_up = pos_up.clamp(min=0.0)
            left_u = pos_up.long()
            right_u = left_u + 1
            alpha_u = (pos_up - left_u.float()).unsqueeze(0).unsqueeze(0)
            up = phase_t_pad[:, :, left_u] + alpha_u * (phase_t_pad[:, :, right_u] - phase_t_pad[:, :, left_u])

            # Apply scale AFTER interpolation, then wrap and sin()
            up_scaled = up.transpose(1, 2) * float(scale)
            up_wrapped = up_scaled - torch.floor(up_scaled / TWO_PI) * TWO_PI
            return torch.sin(up_wrapped)
        phase = torch.cumsum(rad_values, dim=1) * (2.0 * 3.141592653589793)
        return torch.cos(phase)

    # ------------------------------------------------------------------
    # SineGen.forward — FIX 1: deterministic GAUSSIAN noise (Box-Muller)
    # ------------------------------------------------------------------
    def patched_sinegen_forward(self, f0):
        harmonics = torch.arange(
            1, self.harmonic_num + 2, device=f0.device, dtype=f0.dtype,
        ).view(1, 1, -1)
        fn = f0 * harmonics
        sine_waves = self._f02sine(fn) * self.sine_amp
        uv = self._f02uv(f0)
        noise_amp = uv * self.noise_std + (1 - uv) * (self.sine_amp / 3.0)

        # Dynamic time index (avoid baked arange from shape — see _f02sine comment)
        time_index = (torch.cumsum(torch.ones_like(sine_waves[0, :, 0]), dim=0) - 1.0).view(1, -1, 1)
        # Harmonic index is constant-size (harmonic_num + 1), safe as arange
        harm_index = torch.arange(
            sine_waves.shape[2], device=f0.device, dtype=f0.dtype,
        ).view(1, 1, -1)

        u1, u2 = _deterministic_uniform_pair(time_index, harm_index, None, None)
        deterministic_noise = _box_muller(u1, u2)         # ← Gaussian, not uniform

        noise = noise_amp * deterministic_noise
        sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise

    # ------------------------------------------------------------------
    # SourceModuleHnNSF.forward — FIX 1: deterministic GAUSSIAN noise
    # ------------------------------------------------------------------
    def patched_source_forward(self, x):
        with torch.no_grad():
            sine_wavs, uv, _ = self.l_sin_gen(x)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))

        # Dynamic time index (avoid baked arange from shape — see _f02sine comment)
        time_index = (torch.cumsum(torch.ones_like(uv[0, :, 0]), dim=0) - 1.0).view(1, -1, 1)
        filler = torch.zeros_like(time_index)             # second seed axis
        u1, u2 = _deterministic_uniform_pair(time_index, filler, None, None)
        noise = _box_muller(u1, u2) * (self.sine_amp / 3.0)   # ← Gaussian
        noise = noise.expand_as(uv)
        return sine_merge, noise, uv

    # ------------------------------------------------------------------
    # TextEncoder.forward — split bidir LSTM + explicit masked_fill_
    # ------------------------------------------------------------------
    def patched_text_encoder_forward(self, x, input_lengths, m):
        x = self.embedding(x)
        x = x.transpose(1, 2)
        m1 = m.unsqueeze(1)
        x.masked_fill_(m1, 0.0)
        for c in self.cnn:
            x = c(x)
            x.masked_fill_(m1, 0.0)
        x = x.transpose(1, 2)  # [1, seq_len, channels]
        x = run_split_bidir_lstm(self._fwd_lstm, self._bwd_lstm, x, input_lengths)
        x = x.transpose(-1, -2)
        x.masked_fill_(m1, 0.0)
        return x

    # ------------------------------------------------------------------
    # DurationEncoder.forward — split bidir LSTM + explicit mask ops
    # ------------------------------------------------------------------
    def patched_duration_encoder_forward(self, x, style, text_lengths, m):
        masks = m
        x = x.permute(2, 0, 1)
        s = style.expand(x.shape[0], x.shape[1], -1)
        x = torch.cat([x, s], axis=-1)
        x.masked_fill_(masks.unsqueeze(-1).transpose(0, 1), 0.0)
        x = x.transpose(0, 1)
        x = x.transpose(-1, -2)
        for block in self.lstms:
            if isinstance(block, AdaLayerNorm):
                x = block(x.transpose(-1, -2), style).transpose(-1, -2)
                x = torch.cat([x, s.permute(1, 2, 0)], axis=1)
                x.masked_fill_(masks.unsqueeze(-1).transpose(-1, -2), 0.0)
            else:
                x = x.transpose(-1, -2)  # [1, seq_len, features]
                x = run_split_bidir_lstm(
                    block._fwd_lstm, block._bwd_lstm, x, text_lengths,
                )
                x = F.dropout(x, p=self.dropout, training=False)
                x = x.transpose(-1, -2)  # [1, features, seq_len]
        return x.transpose(-1, -2)

    # ------------------------------------------------------------------
    # Apply all patches
    # ------------------------------------------------------------------
    AdainResBlk1d.forward = patched_adain_resblk_forward
    SineGen._f02sine = patched_f02sine
    SineGen.forward = patched_sinegen_forward
    SourceModuleHnNSF.forward = patched_source_forward
    TextEncoder.forward = patched_text_encoder_forward
    DurationEncoder.forward = patched_duration_encoder_forward


# ---------------------------------------------------------------------------
# HAR-as-input patches: move SineGen+STFT outside CoreML
# ---------------------------------------------------------------------------

def apply_har_input_patches():
    """Patch Generator and Decoder to accept precomputed har as input.

    When har is provided, the Generator skips SineGen + STFT entirely,
    eliminating the cumsum→atan2 precision cascade that causes quality
    degradation above ~8 seconds in CoreML.
    """

    _original_generator_forward = Generator.forward

    def generator_forward_har_input(self, x, s, f0_or_har):
        """Generator.forward that accepts precomputed har instead of f0.

        f0_or_har: when har-input mode is active, this is the har tensor
        [B, n_fft+2, T_har] (cat of magnitude + phase from STFT).
        """
        har = f0_or_har  # In har-input mode, this IS the har tensor
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, negative_slope=0.1)
            x_source = self.noise_convs[i](har)
            x_source = self.noise_res[i](x_source, s)
            x = self.ups[i](x)
            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)
            x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x, s)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x, s)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        spec = torch.exp(x[:, :self.post_n_fft // 2 + 1, :])
        phase = torch.sin(x[:, self.post_n_fft // 2 + 1:, :])
        return self.stft.inverse(spec, phase)

    def decoder_forward_har_input(self, asr, F0_curve, N, s, har):
        """Decoder.forward that passes precomputed har to Generator."""
        F0 = self.F0_conv(F0_curve.unsqueeze(1))
        N = self.N_conv(N.unsqueeze(1))
        x = torch.cat([asr, F0, N], axis=1)
        x = self.encode(x, s)
        asr_res = self.asr_res(asr)
        res = True
        for block in self.decode:
            if res:
                x = torch.cat([x, asr_res, F0, N], axis=1)
            x = block(x, s)
            if block.upsample_type != "none":
                res = False
        # Pass har directly to generator instead of f0
        x = self.generator(x, s, har)
        return x

    Generator.forward = generator_forward_har_input
    Decoder.forward = decoder_forward_har_input


def compute_har_pytorch(generator, f0_pred):
    """Compute har tensor using PyTorch (exact, no CoreML precision issues).

    Args:
        generator: The Generator module from model.decoder.generator
        f0_pred: F0 prediction tensor [B, T_f0]

    Returns:
        har: [B, n_fft+2, T_har] tensor (cat of magnitude + phase)
    """
    with torch.no_grad():
        f0_up = generator.f0_upsamp(f0_pred[:, None]).transpose(1, 2)
        har_source, noi_source, uv = generator.m_source(f0_up)
        har_source = har_source.transpose(1, 2).squeeze(1)
        har_spec, har_phase = generator.stft.transform(har_source)
        return torch.cat([har_spec, har_phase], dim=1)


class KokoroCoreMLHarInputWrapper(torch.nn.Module):
    """CoreML wrapper where har is an external input (computed in Swift).

    This eliminates the SineGen + STFT precision cascade by moving the
    fragile computation outside CoreML. The model accepts precomputed har
    and outputs audio directly (exp + sin + iSTFT all stay inside CoreML).
    """

    def __init__(
        self,
        model: KModel,
        max_align_frames: int,
        max_duration_per_token: int,
        samples_per_duration_step: int = SAMPLES_PER_DURATION_STEP,
    ):
        super().__init__()
        self.model = model
        self.max_align_frames = int(max_align_frames)
        self.max_duration_per_token = int(max_duration_per_token)
        self.samples_per_duration_step = int(samples_per_duration_step)

    def forward(
        self,
        input_ids: torch.Tensor,   # [1, seq_len] int64
        ref_s: torch.Tensor,       # [1, 256] fp32
        speed: torch.Tensor,       # [1] fp32
        text_length: torch.Tensor, # [1] int32/int64
        har: torch.Tensor,         # [1, n_fft+2, T_har] fp32
    ):
        seq_len = input_ids.shape[-1]

        tl = text_length.to(dtype=torch.long).clamp(min=1, max=seq_len)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        text_mask = positions >= tl.unsqueeze(1)
        input_lengths = tl

        bert_dur = self.model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.model.bert_encoder(bert_dur).transpose(-1, -2)

        s = ref_s[:, 128:]
        d = self.model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x = run_split_bidir_lstm(
            self.model.predictor._lstm_fwd,
            self.model.predictor._lstm_bwd,
            d, input_lengths,
        )
        duration = self.model.predictor.duration_proj(x)

        speed = speed.reshape(1, 1)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)

        valid_token_mask = positions.squeeze(0) < tl[0]
        pred_dur = pred_dur * valid_token_mask.long()

        cum_dur = torch.cumsum(pred_dur, dim=0)
        capped_cum_dur = torch.clamp(cum_dur, min=0, max=self.max_align_frames)
        pos = torch.arange(self.max_align_frames, device=input_ids.device)
        start = capped_cum_dur - pred_dur
        start = torch.clamp(start, min=0)
        align = (pos.unsqueeze(0) >= start.unsqueeze(1)) & (pos.unsqueeze(0) < capped_cum_dur.unsqueeze(1))
        pred_aln_trg = align.to(d.dtype).unsqueeze(0)

        valid_frames = torch.clamp(cum_dur[-1], min=1, max=self.max_align_frames)

        en = d.transpose(-1, -2) @ pred_aln_trg
        en = en[:, :, :valid_frames]

        _en_t = en.transpose(-1, -2)
        _shared_out = run_split_bidir_lstm(
            self.model.predictor._shared_fwd,
            self.model.predictor._shared_bwd,
            _en_t,
            valid_frames.reshape(1),
        )
        _F0 = _shared_out.transpose(-1, -2)
        for block in self.model.predictor.F0:
            _F0 = block(_F0, s)
        f0_pred = self.model.predictor.F0_proj(_F0).squeeze(1)
        _N = _shared_out.transpose(-1, -2)
        for block in self.model.predictor.N:
            _N = block(_N, s)
        n_pred = self.model.predictor.N_proj(_N).squeeze(1)

        t_en = self.model.text_encoder(input_ids, input_lengths, text_mask)
        asr = (t_en @ pred_aln_trg)[:, :, :valid_frames]

        # Pass har as 5th argument to the patched Decoder.forward
        audio = self.model.decoder(asr, f0_pred, n_pred, ref_s[:, :128], har).reshape(-1)
        audio_length_samples = (valid_frames * self.samples_per_duration_step).to(torch.int32).reshape(1)

        return audio, pred_dur.to(torch.int32), audio_length_samples


class KokoroCoreMLWrapper(torch.nn.Module):
    """Core ML export wrapper for Kokoro model-only inference."""

    def __init__(
        self,
        model: KModel,
        max_align_frames: int,
        max_duration_per_token: int,
        samples_per_duration_step: int = SAMPLES_PER_DURATION_STEP,
    ):
        super().__init__()
        self.model = model
        self.max_align_frames = int(max_align_frames)
        self.max_duration_per_token = int(max_duration_per_token)
        self.samples_per_duration_step = int(samples_per_duration_step)

    def forward(
        self,
        input_ids: torch.Tensor,   # [1, seq_len] int64
        ref_s: torch.Tensor,       # [1, 256] fp32
        speed: torch.Tensor,       # [1] fp32
        text_length: torch.Tensor, # [1] int32/int64
    ):
        seq_len = input_ids.shape[-1]

        # ---- Mask padding tokens using text_length ----
        # CRITICAL: without masking, BERT self-attention mixes real tokens
        # with padding zeros, destroying ALL embeddings. Measured: correlation
        # drops from ~1.0 to 0.05, pred_dur_sum inflates from 112 to 734.
        tl = text_length.to(dtype=torch.long).clamp(min=1, max=seq_len)
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        text_mask = positions >= tl.unsqueeze(1)  # True = padding position
        input_lengths = tl

        bert_dur = self.model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.model.bert_encoder(bert_dur).transpose(-1, -2)

        s = ref_s[:, 128:]
        d = self.model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x = run_split_bidir_lstm(
            self.model.predictor._lstm_fwd,
            self.model.predictor._lstm_bwd,
            d, input_lengths,
        )
        duration = self.model.predictor.duration_proj(x)

        speed = speed.reshape(1, 1)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)

        # Zero out padding token durations — they must not enter alignment
        valid_token_mask = positions.squeeze(0) < tl[0]
        pred_dur = pred_dur * valid_token_mask.long()

        # Alignment via cumsum (CoreML-safe replacement for repeat_interleave + scatter)
        cum_dur = torch.cumsum(pred_dur, dim=0)
        capped_cum_dur = torch.clamp(cum_dur, min=0, max=self.max_align_frames)
        pos = torch.arange(self.max_align_frames, device=input_ids.device)
        start = capped_cum_dur - pred_dur
        start = torch.clamp(start, min=0)
        align = (pos.unsqueeze(0) >= start.unsqueeze(1)) & (pos.unsqueeze(0) < capped_cum_dur.unsqueeze(1))
        pred_aln_trg = align.to(d.dtype).unsqueeze(0)

        # Valid frame count (padding durations are zeroed, so cum_dur[-1] == valid total)
        valid_frames = torch.clamp(cum_dur[-1], min=1, max=self.max_align_frames)

        # Alignment matmul at static max_align_frames for cumsum / pos matrix.
        _d_feat = d.shape[-1]
        en = d.transpose(-1, -2) @ pred_aln_trg   # [1, d_feat, max_align_frames]

        # CRITICAL: Trim to valid_frames before the decoder.
        # The decoder's conv layers + torch.exp() in the Generator amplify
        # any non-zero values at invalid positions exponentially, corrupting
        # the ENTIRE output (measured: 10x amplitude, corr=0.03 when padding
        # 1423 invalid frames).  Trimming ensures the decoder operates on
        # exactly the valid frames, matching the original model's behavior.
        en = en[:, :, :valid_frames]

        # F0Ntrain (inline): shared bidir LSTM + F0/N blocks.
        # Use split bidir LSTM to ensure CoreML handles variable-length
        # sequences correctly (raw bidir LSTM may not handle dynamic
        # lengths properly in the CoreML MIL representation).
        _en_t = en.transpose(-1, -2)
        _shared_out = run_split_bidir_lstm(
            self.model.predictor._shared_fwd,
            self.model.predictor._shared_bwd,
            _en_t,
            valid_frames.reshape(1),
        )
        _F0 = _shared_out.transpose(-1, -2)
        for block in self.model.predictor.F0:
            _F0 = block(_F0, s)
        f0_pred = self.model.predictor.F0_proj(_F0).squeeze(1)
        _N = _shared_out.transpose(-1, -2)
        for block in self.model.predictor.N:
            _N = block(_N, s)
        n_pred = self.model.predictor.N_proj(_N).squeeze(1)

        t_en = self.model.text_encoder(input_ids, input_lengths, text_mask)
        asr = (t_en @ pred_aln_trg)[:, :, :valid_frames]

        audio = self.model.decoder(asr, f0_pred, n_pred, ref_s[:, :128]).reshape(-1)
        audio_length_samples = (valid_frames * self.samples_per_duration_step).to(torch.int32).reshape(1)

        return audio, pred_dur.to(torch.int32), audio_length_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert hexgrad/Kokoro-82M to Core ML .mlpackage")
    parser.add_argument("--repo-id", default="hexgrad/Kokoro-82M", help="Hugging Face repo id")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/kokoro82m.mlpackage"),
        help="Output .mlpackage path",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=510,
        help="Fixed token sequence length (Kokoro usable max is 510).",
    )
    parser.add_argument("--text-length", type=int, default=500, help="Example valid token length for tracing (use large value so CoreML bakes arange sizes that cover all inputs)")
    parser.add_argument(
        "--max-align-frames",
        type=int,
        default=1536,
        help="Fixed alignment frames for static-shape export (controls max chunk audio length).",
    )
    parser.add_argument(
        "--max-duration-per-token",
        type=int,
        default=96,
        help="Clamp duration units per token to prevent pathological expansions.",
    )
    parser.add_argument(
        "--compute-precision",
        choices=["float16", "float32"],
        default="float32",
        help="Core ML compute precision. Use float32 for maximum fidelity.",
    )
    parser.add_argument("--ios-target", type=int, default=17, choices=[16, 17, 18], help="Minimum iOS target")
    parser.add_argument("--seed", type=int, default=1337, help="Torch seed for trace example tensors")
    parser.add_argument("--compile-check", action="store_true", help="Run xcrun coremlcompiler compile check")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it exists")
    return parser.parse_args()


def resolve_ios_target(version: int):
    mapping = {
        16: ct.target.iOS16,
        17: ct.target.iOS17,
        18: ct.target.iOS18,
    }
    return mapping[version]


def remove_if_exists(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def compile_check(mlpackage_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = ["xcrun", "coremlcompiler", "compile", str(mlpackage_path), tmpdir]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout.strip() or "Core ML compile check passed.")


def main() -> None:
    args = parse_args()

    if args.seq_len < 1:
        raise ValueError("--seq-len must be >= 1")
    if args.seq_len > 510:
        raise ValueError("--seq-len must be <= 510 for Kokoro-82M")
    if args.text_length < 1:
        raise ValueError("--text-length must be >= 1")
    if args.max_align_frames < 1:
        raise ValueError("--max-align-frames must be >= 1")
    if args.max_duration_per_token < 1:
        raise ValueError("--max-duration-per-token must be >= 1")

    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )
    if output_path.exists() and args.overwrite:
        remove_if_exists(output_path)

    torch.manual_seed(args.seed)
    apply_export_patches()

    # ------------------------------------------------------------------
    # disable_complex=True → uses CustomSTFT (conv-based, no torch.istft
    # / torch.complex).  Its .inverse() is the ORIGINAL (not patched).
    # ------------------------------------------------------------------
    print(f"Loading Kokoro model from {args.repo_id} ...")
    model = KModel(repo_id=args.repo_id, disable_complex=True).eval()

    print("Splitting bidirectional LSTMs into forward + backward ...")
    prepare_split_bidir_lstms(model)

    wrapper = KokoroCoreMLWrapper(
        model,
        max_align_frames=args.max_align_frames,
        max_duration_per_token=args.max_duration_per_token,
    ).eval()

    seq_len = int(args.seq_len)
    text_len = min(max(1, int(args.text_length)), seq_len)
    vocab_size = model.bert.config.vocab_size

    input_ids = torch.randint(1, vocab_size, (1, seq_len), dtype=torch.long)
    ref_s = torch.randn(1, 256, dtype=torch.float32)
    speed = torch.tensor([1.0], dtype=torch.float32)
    text_length = torch.tensor([text_len], dtype=torch.int32)

    with torch.no_grad():
        audio, pred_dur, audio_length_samples = wrapper(input_ids, ref_s, speed, text_length)
    print(
        "Smoke forward passed: "
        f"audio={tuple(audio.shape)}, pred_dur={tuple(pred_dur.shape)}, "
        f"audio_length_samples={audio_length_samples.tolist()}"
    )

    # ------------------------------------------------------------------
    # FIX 3: Trace with check_trace=False (required for data-dependent
    # control flow) BUT validate numerically afterwards.
    # ------------------------------------------------------------------
    print("Tracing PyTorch model ...")
    traced = torch.jit.trace(
        wrapper,
        (input_ids, ref_s, speed, text_length),
        strict=False,
        check_trace=False,
    )

    # Numerical validation: eager vs traced
    print("Validating trace numerical fidelity ...")
    with torch.no_grad():
        eager_out = wrapper(input_ids, ref_s, speed, text_length)
        traced_out = traced(input_ids, ref_s, speed, text_length)
    output_names = ["audio", "pred_dur", "audio_length_samples"]
    for name, e, t in zip(output_names, eager_out, traced_out):
        diff = (e.float() - t.float()).abs().max().item()
        print(f"  {name:30s} max|eager-traced| = {diff:.6e}")
        if diff > 1e-3:
            print(f"  ⚠️  WARNING: large trace divergence in '{name}' — "
                  "inspect for data-dependent ops baked incorrectly.")

    print("Converting to Core ML ...")
    compute_precision = (
        ct.precision.FLOAT32
        if args.compute_precision == "float32"
        else ct.precision.FLOAT16
    )
    mlmodel = ct.convert(
        traced,
        source="pytorch",
        convert_to="mlprogram",
        compute_precision=compute_precision,
        minimum_deployment_target=resolve_ios_target(args.ios_target),
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=np.int32),
            ct.TensorType(name="ref_s", shape=ref_s.shape, dtype=np.float32),
            ct.TensorType(name="speed", shape=speed.shape, dtype=np.float32),
            ct.TensorType(name="text_length", shape=text_length.shape, dtype=np.int32),
        ],
        outputs=[
            ct.TensorType(name="audio", dtype=np.float32),
            ct.TensorType(name="pred_dur", dtype=np.int32),
            ct.TensorType(name="audio_length_samples", dtype=np.int32),
        ],
    )

    mlmodel.short_description = "Kokoro-82M Core ML export (model-only)"
    mlmodel.author = "Converted with convert_kokoro82m_to_coreml.py"
    mlmodel.input_description["input_ids"] = f"Int token IDs [1, {seq_len}]. Pad with 0s, set text_length to actual count."
    mlmodel.input_description["ref_s"] = "Voice/style embedding [1, 256]."
    mlmodel.input_description["speed"] = "Speech speed scalar in [1] tensor."
    mlmodel.input_description["text_length"] = "Valid token count (includes BOS/EOS) [1] tensor."
    mlmodel.output_description["audio"] = "Generated waveform samples."
    mlmodel.output_description["pred_dur"] = "Predicted token durations (0 for padded tail tokens)."
    mlmodel.output_description["audio_length_samples"] = "Valid generated audio sample count in `audio`."
    mlmodel.user_defined_metadata["source_repo_id"] = args.repo_id
    mlmodel.user_defined_metadata["export_seq_len"] = str(seq_len)
    mlmodel.user_defined_metadata["minimum_ios_target"] = str(args.ios_target)
    mlmodel.user_defined_metadata["compute_precision"] = args.compute_precision
    mlmodel.user_defined_metadata["max_align_frames"] = str(args.max_align_frames)
    mlmodel.user_defined_metadata["max_duration_per_token"] = str(args.max_duration_per_token)
    mlmodel.user_defined_metadata["samples_per_duration_step"] = str(SAMPLES_PER_DURATION_STEP)
    mlmodel.user_defined_metadata["export_notes"] = (
        f"Fixed-shape export ({seq_len} tokens). "
        "Split bidir LSTMs (forward+backward) to eliminate padding contamination, "
        "deterministic Gaussian source/noise patches, "
        "CoreML-safe _f02sine (size= instead of scale_factor=, floor instead of remainder), "
        "BERT attention masking via text_length, "
        "and ORIGINAL CustomSTFT.inverse preserved (no iSTFT modifications)."
    )

    print(f"Saving .mlpackage to {output_path} ...")
    mlmodel.save(str(output_path))
    print(f"Saved: {output_path}")

    if args.compile_check:
        print("Running compile check with xcrun coremlcompiler ...")
        compile_check(output_path)


if __name__ == "__main__":
    main()