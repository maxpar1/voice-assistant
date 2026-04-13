#!/usr/bin/env python3
"""Export two CoreML models for the har-as-input architecture.

Model 1 (Acoustic): input_ids, ref_s, speed, text_length → f0_pred, asr, n_pred, pred_dur, audio_length
Model 2 (Decoder):  asr, f0_pred, n_pred, ref_s_dec, har → audio

Between models, Swift computes har from f0_pred using Float64 HarComputer.
"""

import shutil
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))

from convert_kokoro82m_to_coreml import (
    SAMPLES_PER_DURATION_STEP,
    apply_export_patches,
    apply_har_input_patches,
    compute_har_pytorch,
    prepare_split_bidir_lstms,
    run_split_bidir_lstm,
)
from kokoro import KModel, KPipeline
from kokoro.istftnet import Decoder, Generator


def correlation(a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    num = np.dot(a, b)
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(num / den) if den > 1e-12 else 0.0


class KokoroAcousticWrapper(torch.nn.Module):
    """Model 1: Text → acoustic features (f0_pred, asr, n_pred, etc.)

    Outputs are padded to max_align_frames for static CoreML shapes.
    """

    def __init__(self, model: KModel, max_align_frames: int, max_duration_per_token: int,
                 samples_per_duration_step: int = SAMPLES_PER_DURATION_STEP):
        super().__init__()
        self.model = model
        self.max_align_frames = int(max_align_frames)
        self.max_duration_per_token = int(max_duration_per_token)
        self.samples_per_duration_step = int(samples_per_duration_step)

    def forward(self, input_ids, ref_s, speed, text_length):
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
        f0_pred = self.model.predictor.F0_proj(_F0).squeeze(1)  # [1, valid_frames]

        _N = _shared_out.transpose(-1, -2)
        for block in self.model.predictor.N:
            _N = block(_N, s)
        n_pred = self.model.predictor.N_proj(_N).squeeze(1)  # [1, valid_frames]

        t_en = self.model.text_encoder(input_ids, input_lengths, text_mask)
        asr = (t_en @ pred_aln_trg)[:, :, :valid_frames]  # [1, 512, valid_frames]

        # Note: f0_pred and n_pred are at 2x alignment frame rate (F0/N blocks upsample by 2)
        # asr is at 1x alignment frame rate
        # The decoder's F0_conv/N_conv (stride=2) downsample f0/n back to 1x for the cat
        ref_s_dec = ref_s[:, :128]

        audio_length_samples = (valid_frames * self.samples_per_duration_step).to(torch.int32).reshape(1)

        # Output variable-sized tensors (no padding — CoreML handles dynamic shapes)
        return (
            f0_pred,               # [1, 2*valid_frames]
            asr,                   # [1, 512, valid_frames]
            n_pred,                # [1, 2*valid_frames]
            ref_s_dec,             # [1, 128]
            pred_dur.to(torch.int32),  # [seq_len]
            audio_length_samples,  # [1]
        )


class KokoroDecoderHarWrapper(torch.nn.Module):
    """Model 2: Decoder with har input → audio.

    Takes the intermediate tensors from Model 1 plus precomputed har.
    """

    def __init__(self, model: KModel):
        super().__init__()
        self.decoder = model.decoder

    def forward(self, asr, f0_pred, n_pred, ref_s_dec, har):
        """
        asr:       [1, 512, T] (padded)
        f0_pred:   [1, T] (padded)
        n_pred:    [1, T] (padded)
        ref_s_dec: [1, 128]
        har:       [1, 22, T_har]

        Returns: audio [T_audio] (flat)
        """
        audio = self.decoder(asr, f0_pred, n_pred, ref_s_dec, har)
        return audio.reshape(-1)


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

    seq_len = 510
    max_align_frames = int((seq_len - 2) * 96 * 0.15)

    print("=" * 60)
    print("TWO-MODEL EXPORT")
    print("=" * 60)

    # Step 1: Load model with standard patches
    print("\n1. Loading model...")
    apply_export_patches()
    model = KModel(repo_id="hexgrad/Kokoro-82M", disable_complex=True).eval()
    prepare_split_bidir_lstms(model)

    kpipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
    voice = kpipeline.load_voice("af_heart")

    outputs = list(kpipeline(text, split_pattern=None, model=None))
    phoneme_text = " ".join(item.phonemes for item in outputs if item.phonemes).strip()
    all_token_ids = [int(model.vocab[ch]) for ch in phoneme_text if ch in model.vocab]
    print(f"   Token count: {len(all_token_ids)}")

    ids = [0] + all_token_ids + [0]
    true_tc = min(len(ids), seq_len)
    ids_padded = ids[:seq_len] + [0] * max(0, seq_len - len(ids))
    count = len(all_token_ids)
    ref = voice[min(max(count - 1, 0), voice.shape[0] - 1)] if voice.ndim == 3 else voice[0:1]
    if ref.ndim == 1:
        ref = ref.unsqueeze(0)

    input_ids = torch.tensor([ids_padded], dtype=torch.long)
    ref_s = ref.float()
    speed = torch.tensor([1.0])
    tl = torch.tensor([true_tc], dtype=torch.int32)

    # Step 2: Get PyTorch reference audio
    print("\n2. Getting PyTorch reference audio...")
    from convert_kokoro82m_to_coreml import KokoroCoreMLWrapper
    normal_wrapper = KokoroCoreMLWrapper(
        model, max_align_frames=max_align_frames, max_duration_per_token=96
    ).eval()
    with torch.no_grad():
        pt_audio, pt_dur, pt_alen = normal_wrapper(input_ids, ref_s, speed, tl)
    pt_np = pt_audio.numpy().reshape(-1)[:int(pt_alen.item())]
    print(f"   Reference: {len(pt_np)} samples = {len(pt_np)/24000:.2f}s")

    # Step 3: Test acoustic model
    print("\n3. Testing acoustic model...")
    acoustic = KokoroAcousticWrapper(
        model, max_align_frames=max_align_frames, max_duration_per_token=96
    ).eval()
    with torch.no_grad():
        f0_pred, asr, n_pred, ref_s_dec, pred_dur_out, audio_len = acoustic(
            input_ids, ref_s, speed, tl
        )
    vf = asr.shape[-1]     # valid_frames (alignment rate)
    f0_vf = f0_pred.shape[-1]  # 2*valid_frames (f0 rate)
    print(f"   f0_pred: {f0_pred.shape} (asr_frames={vf}, f0_frames={f0_vf})")
    print(f"   asr:     {asr.shape}")
    print(f"   n_pred:  {n_pred.shape}")
    print(f"   audio_length_samples: {audio_len.item()}")

    # Step 4: Compute har from f0_pred
    print("\n4. Computing har from f0_pred...")
    har = compute_har_pytorch(model.decoder.generator, f0_pred)
    print(f"   har: {har.shape}")

    # Step 5: Apply har-input patches and test decoder
    print("\n5. Testing decoder with har input...")
    apply_har_input_patches()

    decoder_wrapper = KokoroDecoderHarWrapper(model).eval()
    with torch.no_grad():
        dec_audio = decoder_wrapper(asr, f0_pred, n_pred, ref_s_dec, har)
    dec_np = dec_audio.numpy()[:int(audio_len.item())]
    pt_corr = correlation(pt_np, dec_np)
    print(f"   Decoder audio: {len(dec_np)} samples")
    print(f"   PyTorch two-model vs reference: corr={pt_corr:.6f}")

    if pt_corr < 0.999:
        print(f"   WARNING: Two-model PyTorch consistency check failed!")
        return

    # Step 6: Trace and export acoustic model
    print("\n6. Exporting acoustic model...")
    acoustic_traced = torch.jit.trace(
        acoustic, (input_ids, ref_s, speed, tl),
        strict=False, check_trace=False,
    )

    # Validate trace
    with torch.no_grad():
        t_f0, t_asr, t_n, t_ref, t_dur, t_alen = acoustic_traced(input_ids, ref_s, speed, tl)
    print(f"   Trace f0_pred max_diff: {float((f0_pred - t_f0).abs().max()):.6f}")
    print(f"   Trace asr shape: {t_asr.shape}, f0 shape: {t_f0.shape}")

    acoustic_path = Path("outputs/kokoro_acoustic.mlpackage")
    if acoustic_path.exists():
        shutil.rmtree(acoustic_path)

    acoustic_ml = ct.convert(
        acoustic_traced,
        source="pytorch",
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=np.int32),
            ct.TensorType(name="ref_s", shape=ref_s.shape, dtype=np.float32),
            ct.TensorType(name="speed", shape=speed.shape, dtype=np.float32),
            ct.TensorType(name="text_length", shape=tl.shape, dtype=np.int32),
        ],
        outputs=[
            ct.TensorType(name="f0_pred", dtype=np.float32),      # [1, 2*valid_frames]
            ct.TensorType(name="asr", dtype=np.float32),           # [1, 512, valid_frames]
            ct.TensorType(name="n_pred", dtype=np.float32),        # [1, 2*valid_frames]
            ct.TensorType(name="ref_s_dec", dtype=np.float32),     # [1, 128]
            ct.TensorType(name="pred_dur", dtype=np.int32),        # [seq_len]
            ct.TensorType(name="audio_length_samples", dtype=np.int32),  # [1]
        ],
    )
    acoustic_ml.save(str(acoustic_path))
    print(f"   Saved: {acoustic_path}")

    # Step 7: Trace and export decoder model
    print("\n7. Exporting decoder model...")
    decoder_traced = torch.jit.trace(
        decoder_wrapper,
        (asr, f0_pred, n_pred, ref_s_dec, har),
        strict=False, check_trace=False,
    )

    # Validate trace
    with torch.no_grad():
        trace_dec = decoder_traced(asr, f0_pred, n_pred, ref_s_dec, har)
    trace_np = trace_dec.numpy()[:int(audio_len.item())]
    trace_corr = correlation(pt_np, trace_np)
    print(f"   Trace vs reference: corr={trace_corr:.6f}")

    decoder_path = Path("outputs/kokoro_decoder.mlpackage")
    if decoder_path.exists():
        shutil.rmtree(decoder_path)

    # Use flexible shapes for decoder (valid_frames varies per utterance)
    max_dur = max_align_frames
    max_f0_dur = max_dur * 2  # f0/n are at 2x alignment rate
    # T_har = (f0_dur * 300 + 2*pad) // hop + 1 ≈ f0_dur * 60 + 1
    max_t_har = max_f0_dur * 60 + 1

    decoder_ml = ct.convert(
        decoder_traced,
        source="pytorch",
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS17,
        inputs=[
            ct.TensorType(name="asr", shape=ct.Shape(
                shape=(1, 512, ct.RangeDim(lower_bound=1, upper_bound=max_dur, default=vf))
            ), dtype=np.float32),
            ct.TensorType(name="f0_pred", shape=ct.Shape(
                shape=(1, ct.RangeDim(lower_bound=2, upper_bound=max_f0_dur, default=f0_vf))
            ), dtype=np.float32),
            ct.TensorType(name="n_pred", shape=ct.Shape(
                shape=(1, ct.RangeDim(lower_bound=2, upper_bound=max_f0_dur, default=f0_vf))
            ), dtype=np.float32),
            ct.TensorType(name="ref_s_dec", shape=(1, 128), dtype=np.float32),
            ct.TensorType(name="har", shape=ct.Shape(
                shape=(1, 22, ct.RangeDim(lower_bound=1, upper_bound=max_t_har, default=har.shape[2]))
            ), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="audio", dtype=np.float32),
        ],
    )
    decoder_ml.save(str(decoder_path))
    print(f"   Saved: {decoder_path}")

    # Save intermediates for standalone CoreML test (avoids torch+coreml segfault)
    print("\n8. Saving intermediates for CoreML test...")
    out_dir = Path("outputs/two_model_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez(str(out_dir / "pytorch_inputs.npz"),
        input_ids=input_ids.numpy().astype(np.int32),
        ref_s=ref_s.numpy(),
        speed=speed.numpy(),
        text_length=tl.numpy().astype(np.int32),
        f0_pred=f0_pred.numpy(),
        asr=asr.numpy(),
        n_pred=n_pred.numpy(),
        ref_s_dec=ref_s_dec.numpy(),
        har=har.numpy(),
    )
    np.save(str(out_dir / "pytorch_reference.npy"), pt_np)

    # Also save WAVs
    import scipy.io.wavfile as wav
    wav.write(str(out_dir / "pytorch_reference.wav"), 24000, pt_np)

    print(f"   Saved to {out_dir}/")
    print("\nExport complete! Run test_two_models_cml_only.py to test the CoreML pipeline.")


if __name__ == "__main__":
    main()
