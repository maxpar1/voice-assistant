#!/usr/bin/env python3
"""Validate Swift HarComputer logic against PyTorch compute_har_pytorch.

Reimplements the Swift HarComputer algorithm in Python/numpy (Float64)
and compares against PyTorch's actual output at each pipeline stage.
This catches bugs before we need to run Swift.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from convert_kokoro82m_to_coreml import (
    apply_export_patches,
    compute_har_pytorch,
    prepare_split_bidir_lstms,
)
from kokoro import KModel, KPipeline


def correlation(a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    num = np.dot(a, b)
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(num / den) if den > 1e-12 else 0.0


# ---- Swift HarComputer reimplementation in Python (Float64) ----

class SwiftHarComputer:
    """Exact Python reimplementation of HarComputer.swift for validation."""

    def __init__(self, params_path=None):
        self.sampling_rate = 24000.0
        self.upsample_scale = 300
        self.harmonic_num = 8
        self.sine_amp = 0.1
        self.noise_std = 0.003
        self.voiced_threshold = 10.0

        self.filter_length = 20
        self.hop_length = 5
        self.freq_bins = 11
        self.stft_center = True

        # l_linear weights (same as HarComputer.swift)
        self.linear_weight = np.array([
            -0.08154186606407166,
            -0.1851966679096222,
            -0.18263398110866547,
            -0.17837205529212952,
            -0.09873894602060318,
            0.0826403945684433,
            0.08743999153375626,
            -0.39068546891212463,
            -0.5477443337440491,
        ], dtype=np.float64)
        self.linear_bias = -0.02945026010274887

        # Build DFT kernels (same formula as Swift init)
        window = np.array([
            0.5 * (1.0 - np.cos(2 * np.pi * n / self.filter_length))
            for n in range(self.filter_length)
        ], dtype=np.float64)
        n_fft = float(self.filter_length)
        self.dft_real = np.zeros((self.freq_bins, self.filter_length), dtype=np.float64)
        self.dft_imag = np.zeros((self.freq_bins, self.filter_length), dtype=np.float64)
        for k in range(self.freq_bins):
            for n in range(self.filter_length):
                angle = 2 * np.pi * k * n / n_fft
                self.dft_real[k, n] = np.cos(angle) * window[n]
                self.dft_imag[k, n] = -np.sin(angle) * window[n]

    def upsample_nearest(self, inp, scale):
        """Nearest-neighbor upsample (matching nn.Upsample default)."""
        out_len = int(len(inp) * scale)
        output = np.zeros(out_len, dtype=np.float64)
        for i in range(out_len):
            output[i] = inp[int(i / scale)]
        return output

    def upsample_linear(self, inp, scale):
        """Linear interpolation upsample (align_corners=False)."""
        in_len = len(inp)
        out_len = int(in_len * scale)
        output = np.zeros(out_len, dtype=np.float64)
        for i in range(out_len):
            src_pos = max(0.0, (i + 0.5) / scale - 0.5)
            left = int(src_pos)
            right = min(left + 1, in_len - 1)
            left_c = min(left, in_len - 1)
            alpha = src_pos - left
            output[i] = inp[left_c] + alpha * (inp[right] - inp[left_c])
        return output

    def compute_har(self, f0_pred, f0_upsample_mode="nearest"):
        """
        Compute har from f0_pred (frame-rate).
        f0_pred: 1D numpy array of f0 values in Hz
        Returns: har as [22, T_har] numpy array (float32)
        """
        total_harmonics = self.harmonic_num + 1  # 9
        scale = self.upsample_scale

        # Step 1: Upsample f0 to audio rate
        f0_double = f0_pred.astype(np.float64)
        if f0_upsample_mode == "nearest":
            f0_up = self.upsample_nearest(f0_double, float(scale))
        else:
            f0_up = self.upsample_linear(f0_double, float(scale))
        T = len(f0_up)

        # Step 2: Deterministic initial phases
        initial_phase = np.zeros(total_harmonics, dtype=np.float64)
        initial_phase[0] = 0.0
        for h in range(1, total_harmonics):
            v = np.sin(0.0 * 12.9898 + h * 78.233) * 43758.5453
            initial_phase[h] = (v - np.floor(v)) * 2.0 * np.pi

        N = T // scale
        if N <= 0:
            return np.zeros((22, 1), dtype=np.float32)

        sine_waves = np.zeros((total_harmonics, T), dtype=np.float64)

        for h in range(total_harmonics):
            # Compute normalized frequencies
            rad_values = np.zeros(T, dtype=np.float64)
            for t in range(T):
                freq = f0_up[t] * (h + 1)
                rad_values[t] = freq / self.sampling_rate
                rad_values[t] = rad_values[t] - np.floor(rad_values[t])
            # Add initial phase at first sample
            rad_values[0] += initial_phase[h] / (2.0 * np.pi)

            # Downsample T→N (align_corners=False)
            half = (scale - 1.0) / 2.0
            down = np.zeros(N, dtype=np.float64)
            for i in range(N):
                pos = i * scale + half
                left = int(pos)
                right = min(left + 1, T - 1)
                left_c = min(left, T - 1)
                alpha = pos - left
                down[i] = rad_values[left_c] + alpha * (rad_values[right] - rad_values[left_c])

            # Cumsum (Float64 — no precision issue)
            TWO_PI = 2.0 * np.pi
            phase = np.zeros(N, dtype=np.float64)
            acc = 0.0
            for i in range(N):
                acc += down[i]
                phase[i] = acc * TWO_PI

            # Upsample N→T (align_corners=False)
            for t in range(T):
                pos = max(0.0, (t + 0.5) / scale - 0.5)
                left = int(pos)
                right = min(left + 1, N - 1)
                left_c = min(left, N - 1)
                alpha = pos - left
                interpolated = phase[left_c] + alpha * (phase[right] - phase[left_c])
                scaled = interpolated * scale
                wrapped = scaled - np.floor(scaled / TWO_PI) * TWO_PI
                sine_waves[h, t] = np.sin(wrapped)

        # Step 3: Apply sine_amp
        sine_waves *= self.sine_amp

        # Step 4: l_linear + tanh
        har_source = np.zeros(T, dtype=np.float64)
        for t in range(T):
            val = self.linear_bias
            for h in range(total_harmonics):
                val += sine_waves[h, t] * self.linear_weight[h]
            har_source[t] = np.tanh(val)

        # Step 5: CustomSTFT
        pad_len = self.filter_length // 2 if self.stft_center else 0
        padded_len = T + 2 * pad_len
        padded = np.zeros(padded_len, dtype=np.float64)
        padded[:pad_len] = har_source[0]  # replicate left
        padded[pad_len:pad_len + T] = har_source
        padded[pad_len + T:] = har_source[-1]  # replicate right

        num_frames = max(0, (padded_len - self.filter_length) // self.hop_length + 1)
        magnitude = np.zeros((self.freq_bins, num_frames), dtype=np.float64)
        stft_phase = np.zeros((self.freq_bins, num_frames), dtype=np.float64)

        for frame in range(num_frames):
            base = frame * self.hop_length
            for k in range(self.freq_bins):
                re = 0.0
                im = 0.0
                for n in range(self.filter_length):
                    x = padded[base + n]
                    re += x * self.dft_real[k, n]
                    im += x * self.dft_imag[k, n]
                magnitude[k, frame] = np.sqrt(re * re + im * im + 1e-14)
                stft_phase[k, frame] = np.arctan2(im, re)

        # Step 6: Concatenate [magnitude; phase] → har [22, numFrames]
        har = np.concatenate([magnitude, stft_phase], axis=0).astype(np.float32)
        return har


def main():
    torch.manual_seed(1337)

    text = (
        "Boston is the capital of Massachusetts and the largest city in New England. "
        "It's known for its rich history\u2014think the Freedom Trail, Paul Revere's ride, "
        "and the Boston Tea Party\u2014alongside world\u2011class universities like Harvard and MIT, "
        "a vibrant arts scene, and a strong sports culture with the Red Sox, Celtics, and Bruins. "
        "The city blends historic brick row houses with modern skyscrapers, and its neighborhoods "
        "each have their own distinct vibe"
    )

    print("=" * 60)
    print("VALIDATE SWIFT HAR COMPUTER")
    print("=" * 60)

    # Step 1: Load model
    print("\n1. Loading model...")
    apply_export_patches()
    model = KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=True).eval()
    prepare_split_bidir_lstms(model)

    kpipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
    voice = kpipeline.load_voice("af_heart")

    # Prepare inputs
    outputs = list(kpipeline(text, split_pattern=None, model=None))
    phoneme_text = " ".join(item.phonemes for item in outputs if item.phonemes).strip()
    all_token_ids = []
    for ch in phoneme_text:
        tok = model.vocab.get(ch)
        if tok is not None:
            all_token_ids.append(int(tok))
    print(f"   Token count: {len(all_token_ids)}")

    seq_len = 510
    ids = [0] + all_token_ids + [0]
    true_tc = min(len(ids), seq_len)
    ids_padded = ids[:seq_len] + [0] * max(0, seq_len - len(ids))

    count = len(all_token_ids)
    if voice.ndim == 3:
        idx = min(max(count - 1, 0), voice.shape[0] - 1)
        ref = voice[idx]
    else:
        ref = voice[0:1]
    if ref.ndim == 1:
        ref = ref.unsqueeze(0)

    input_ids = torch.tensor([ids_padded], dtype=torch.long)
    ref_s = ref.float()
    speed = torch.tensor([1.0])
    tl = torch.tensor([true_tc], dtype=torch.int32)

    # Step 2: Get f0_pred from the model
    print("\n2. Capturing f0_pred from model forward pass...")
    from convert_kokoro82m_to_coreml import KokoroCoreMLWrapper, SAMPLES_PER_DURATION_STEP

    max_align_frames = int((seq_len - 2) * 96 * 0.15)
    wrapper = KokoroCoreMLWrapper(
        model, max_align_frames=max_align_frames, max_duration_per_token=96
    ).eval()

    captured = {}
    def hook_fn(module, inputs, output):
        captured['f0_pred'] = inputs[1].detach().clone()
    hook = model.decoder.register_forward_hook(hook_fn)
    with torch.no_grad():
        wrapper(input_ids, ref_s, speed, tl)
    hook.remove()

    f0_pred = captured['f0_pred']
    print(f"   f0_pred shape: {f0_pred.shape}")
    print(f"   f0_pred range: [{f0_pred.min():.1f}, {f0_pred.max():.1f}] Hz")

    # Step 3: Compute PyTorch har (ground truth)
    print("\n3. Computing PyTorch har (ground truth)...")
    gen = model.decoder.generator
    pt_har = compute_har_pytorch(gen, f0_pred)
    pt_har_np = pt_har.numpy()[0]  # [22, T_har]
    print(f"   PyTorch har shape: {pt_har_np.shape}")
    print(f"   PyTorch har range: [{pt_har_np.min():.4f}, {pt_har_np.max():.4f}]")

    # Step 4: Compute Swift-reimplemented har (nearest f0 upsample)
    print("\n4. Computing Swift-reimplemented har (nearest f0 upsample)...")
    swift_comp = SwiftHarComputer()
    f0_pred_1d = f0_pred.numpy().flatten()  # [T_f0]
    swift_har_nearest = swift_comp.compute_har(f0_pred_1d, f0_upsample_mode="nearest")
    print(f"   Swift har (nearest) shape: {swift_har_nearest.shape}")

    # Step 5: Also test with linear f0 upsample (what Swift currently does)
    print("\n5. Computing Swift-reimplemented har (linear f0 upsample)...")
    swift_har_linear = swift_comp.compute_har(f0_pred_1d, f0_upsample_mode="linear")
    print(f"   Swift har (linear) shape: {swift_har_linear.shape}")

    # Step 6: Compare
    print("\n" + "=" * 60)
    print("COMPARISON RESULTS")
    print("=" * 60)

    # Ensure same shape
    min_frames = min(pt_har_np.shape[1], swift_har_nearest.shape[1], swift_har_linear.shape[1])
    pt_flat = pt_har_np[:, :min_frames].flatten()
    nearest_flat = swift_har_nearest[:, :min_frames].flatten()
    linear_flat = swift_har_linear[:, :min_frames].flatten()

    # Correlation
    corr_nearest = correlation(pt_flat, nearest_flat)
    corr_linear = correlation(pt_flat, linear_flat)
    diff_nearest = float(np.abs(pt_flat - nearest_flat).max())
    diff_linear = float(np.abs(pt_flat - linear_flat).max())
    rmsd_nearest = float(np.sqrt(np.mean((pt_flat - nearest_flat) ** 2)))
    rmsd_linear = float(np.sqrt(np.mean((pt_flat - linear_flat) ** 2)))

    print(f"\n  PyTorch har shape: {pt_har_np.shape}")
    print(f"  Swift har shapes: nearest={swift_har_nearest.shape}, linear={swift_har_linear.shape}")
    print(f"  Comparison frames: {min_frames}")

    print(f"\n  NEAREST f0 upsample (correct):")
    print(f"    Correlation: {corr_nearest:.6f}")
    print(f"    Max diff:    {diff_nearest:.6f}")
    print(f"    RMSD:        {rmsd_nearest:.6f}")

    print(f"\n  LINEAR f0 upsample (current Swift bug):")
    print(f"    Correlation: {corr_linear:.6f}")
    print(f"    Max diff:    {diff_linear:.6f}")
    print(f"    RMSD:        {rmsd_linear:.6f}")

    # Break down by magnitude vs phase
    pt_mag = pt_har_np[:11, :min_frames].flatten()
    pt_phase = pt_har_np[11:, :min_frames].flatten()
    near_mag = swift_har_nearest[:11, :min_frames].flatten()
    near_phase = swift_har_nearest[11:, :min_frames].flatten()

    print(f"\n  NEAREST breakdown:")
    print(f"    Magnitude corr: {correlation(pt_mag, near_mag):.6f}, max_diff: {float(np.abs(pt_mag - near_mag).max()):.6f}")
    print(f"    Phase corr:     {correlation(pt_phase, near_phase):.6f}, max_diff: {float(np.abs(pt_phase - near_phase).max()):.6f}")

    # Step 7: Audio quality test — run Swift har through CoreML decoder
    print("\n" + "=" * 60)
    print("AUDIO QUALITY TEST")
    print("=" * 60)

    print("\n  Loading har-input CoreML model...")
    model_path = Path("outputs/kokoro82m_har_input.mlpackage")
    if not model_path.exists():
        print(f"  ERROR: {model_path} not found. Run test_har_input.py first.")
        return

    import coremltools as ct
    mlmodel = ct.models.MLModel(str(model_path), compute_units=ct.ComputeUnit.CPU_ONLY)

    # Test with nearest (correct) har
    har_nearest_tensor = torch.tensor(swift_har_nearest).unsqueeze(0)  # [1, 22, T_har]
    cml_out_nearest = mlmodel.predict({
        "input_ids": input_ids.numpy().astype(np.int32),
        "ref_s": ref_s.numpy(),
        "speed": speed.numpy(),
        "text_length": tl.numpy().astype(np.int32),
        "har": har_nearest_tensor.numpy(),
    })

    # Also get PyTorch reference audio
    pt_audio_out, pt_dur, pt_alen = wrapper(input_ids, ref_s, speed, tl)
    pt_np = pt_audio_out.numpy().reshape(-1)[:int(pt_alen.item())]

    cml_audio_nearest = cml_out_nearest["audio"].flatten().astype(np.float32)
    cml_alen = int(cml_out_nearest["audio_length_samples"].flatten()[0])
    cml_np_nearest = cml_audio_nearest[:cml_alen]

    audio_corr_nearest = correlation(pt_np, cml_np_nearest)
    audio_diff_nearest = float(np.abs(pt_np[:len(cml_np_nearest)] - cml_np_nearest[:len(pt_np)]).max())

    print(f"\n  PyTorch reference: {len(pt_np)} samples = {len(pt_np)/24000:.2f}s")
    print(f"  CoreML (nearest har): {len(cml_np_nearest)} samples = {len(cml_np_nearest)/24000:.2f}s")
    print(f"  Audio correlation:    {audio_corr_nearest:.6f}")
    print(f"  Audio max diff:       {audio_diff_nearest:.6f}")

    if audio_corr_nearest > 0.999:
        print(f"  Status: PERFECT — Swift HarComputer will produce great audio!")
    elif audio_corr_nearest > 0.99:
        print(f"  Status: GOOD — minor differences, should sound fine")
    elif audio_corr_nearest > 0.95:
        print(f"  Status: ACCEPTABLE — noticeable but usable")
    else:
        print(f"  Status: NEEDS WORK — significant quality difference")

    # Save WAVs
    import scipy.io.wavfile as wav
    out_dir = Path("outputs/har_validation")
    out_dir.mkdir(parents=True, exist_ok=True)
    wav.write(str(out_dir / "pytorch_reference.wav"), 24000, pt_np)
    wav.write(str(out_dir / "swift_nearest_har.wav"), 24000, cml_np_nearest)
    print(f"\n  Saved WAVs to {out_dir}/")

    print("\n" + "=" * 60)
    if audio_corr_nearest > 0.99:
        print("RESULT: Swift HarComputer logic VALIDATED")
    else:
        print("RESULT: Swift HarComputer needs fixes")
    print("=" * 60)


if __name__ == "__main__":
    main()
