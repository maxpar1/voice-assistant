# Kokoro-82M CoreML Conversion Status

## Goal
Convert Kokoro-82M TTS model to CoreML `.mlpackage` for on-device iPhone inference.
The CoreML output must sound identical to the **original unpatched PyTorch** (`kmodel.forward_with_tokens()`).

## Gold Standard
`kmodel.forward_with_tokens()` — original model, no patches, no padding, uses `pack_padded_sequence`, `torch.randn`, `% 1`, `scale_factor=`.

## Test Command
```bash
cd voice-assistant
uv run python scripts/test_kokoro_mlpackage_local.py \
  --mlpackage scripts/outputs/kokoro82m_split_bidir.mlpackage \
  --text "Hey there! How is your day going so far?"
```
Produces `coreml.wav` (CoreML) and `pytorch.wav` (original PyTorch). Listen to both.

---

## Current Status: corr=0.9826, SNR=15.0 dB

**Latest build works.** CoreML output closely matches original unpatched PyTorch.

| Metric | Value |
|--------|-------|
| Correlation | 0.9826 |
| SNR | 15.0 dB |
| CoreML range | [-0.183, 0.389] |
| PyTorch range | [-0.186, 0.391] |
| Audio length match | Yes (67200 samples both) |

**One warning persists**: coremltools emits `RuntimeWarning: You will not be able to run predict()` with error code -5 during save. However, the model **does run correctly** via the test harness (CPU_ONLY). This warning may affect iOS deployment — needs testing on actual device.

---

## Root Causes Identified (ALL SOLVED)

### 1. BERT Masking (FIXED)
- BERT self-attention was processing padding tokens
- Fix: Pass `attention_mask=(~text_mask).int()` to BERT

### 2. Bidirectional LSTM Contamination (FIXED)
- `pack_padded_sequence` is untraceable → removed for export
- Without it, backward LSTM processes padding zeros → contaminates valid tokens
- Fix: Split each bidir LSTM into separate fwd/bwd unidirectional LSTMs; backward reverses only valid tokens via gather indices
- Affects: TextEncoder.lstm, ProsodyPredictor.lstm, ProsodyPredictor.shared, DurationEncoder.lstms

### 3. Decoder Frame Contamination (FIXED)
- Wrapper passed `max_align_frames=1536` frames to decoder, but only ~113 valid
- `Generator.forward()`: `spec = torch.exp(x)` amplifies garbage exponentially
- Fix: Dynamic trim `en` and `asr` to `valid_frames` before decoder
- Required manual linear interpolation in `_f02sine` (see below)

### 4. SineGen _f02sine Interpolation (FIXED)
- Original uses `F.interpolate(scale_factor=, mode="linear")` which coremltools rejects
- Our `size=` patch worked statically but fails with dynamic trim (dynamic T)
- Fix: Manual linear interpolation with basic tensor ops (arange, gather, lerp)
- Uses correct `align_corners=False` grid: `src_pos(i) = (i + 0.5) * S/D - 0.5`

---

## Approaches Tried (Chronological Log)

### A: Zero-masking F0/N at invalid frame positions — FAILED
- Masked f0_pred and n_pred to zero at positions >= valid_frames
- Had to account for 2x upsample: f0_pred has length `valid_frames * 2`, not `valid_frames`
- Result: Range went from [-1.8, 1.5] to [-4.1, 4.7] — WORSE
- Why: Sharp zero boundary creates Gibbs-like ringing that conv layers amplify

### B: Zero-masking shared LSTM output at invalid positions — FAILED
- Split shared LSTM + masked output to zero at invalid frame positions
- Result: Range [-27.8, 29.8] — MUCH WORSE
- Why: Sharp zero transition fed through many conv layers + exp() = catastrophic amplification

### C: Dynamic trim before decoder — PYTORCH WORKS, COREML BLOCKED
- Trim `en` and `asr` to `valid_frames` before passing to shared LSTM / decoder
- PyTorch result: corr=0.980 vs original — MATCHES ORIGINAL
- CoreML error: `ValueError: input to the "torch_upsample_bilinear" op must have rank 4`
- Location: `decoder/generator/m_source/l_sin_gen/up`
- Why: `F.interpolate(size=T)` in `_f02sine` gets dynamic T. coremltools can't handle it.

### D: Use `scale_factor=` instead of `size=` in _f02sine — FAILED
- Changed `F.interpolate(size=T_down)` to `F.interpolate(scale_factor=1/300)`
- CoreML error: `NotImplementedError: recompute_scale_factor = False, align_corners = False with float output size`
- coremltools rejects fractional scale_factor with align_corners=False
- **Ruled out**: coremltools fundamentally doesn't support this combination

### D2: Use `scale_factor=` + `align_corners=True` — CONVERTS BUT BAD QUALITY
- Converts to CoreML successfully, model runs
- PyTorch wrapper corr=0.27 vs original — **terrible quality**
- Root cause: `align_corners=True` uses a completely different interpolation grid
- Verified: correlation between align_corners=True and False sine output is -0.001 (uncorrelated)
- **Ruled out**: align_corners=True is functionally wrong for this use case

### D3: Nearest-neighbor interpolation (stride slice + F.interpolate mode="nearest") — BAD QUALITY
- Strided indexing `rv_t[:, :, ::300]` for downsampling
- `F.interpolate(scale_factor=300, mode="nearest")` for upsampling
- Converts to CoreML successfully, model runs
- PyTorch wrapper corr=0.28 vs original — **terrible quality**
- Why: Nearest-neighbor creates staircase phase → discontinuous harmonics
- **Ruled out**: phase computation requires smooth (linear) interpolation

### C+D4: Dynamic trim + manual linear interpolation — SUCCESS (CURRENT)
- Same dynamic trim as Approach C (proven corr=0.98 in PyTorch)
- Replace F.interpolate with manual linear interpolation using basic ops:
  - `torch.arange(N)` for position grids
  - Tensor indexing `rv_t[:, :, left_idx]` for gathering
  - `left + alpha * (right - left)` for interpolation
- Uses correct `align_corners=False` grid formula
- Manual interp matches F.interpolate(align_corners=False): corr=0.99995
- **PyTorch wrapper: corr=0.982 vs original**
- **CoreML conversion: SUCCESS, compile check: PASS**
- **CoreML vs PyTorch: corr=0.9826, SNR=15.0 dB**

---

## Key Discovery: align_corners Matters Enormously

| Method | align_corners | Corr vs original |
|--------|--------------|-------------------|
| F.interpolate(size=, mode=linear) | False | 0.980 |
| Manual interp (arange+gather+lerp) | False grid | 0.982 |
| F.interpolate(scale_factor=, mode=linear) | True | 0.265 |
| F.interpolate(scale_factor=, mode=nearest) | N/A | 0.281 |

The `align_corners=False` grid samples at window centers: `pos(i) = (i+0.5) * S/D - 0.5`
The `align_corners=True` grid samples at endpoints: `pos(i) = i * (S-1)/(D-1)`
For large scale factors (300x), these produce completely different sampling positions.

---

## Architecture Reference

```
Wrapper.forward(input_ids[1,510], ref_s[1,256], speed[1], text_length[1])
  │
  ├─ BERT(input_ids, attention_mask) → bert_dur [1, 510, 768]
  ├─ bert_encoder(bert_dur) → d_en [1, 768, 510]  (transposed)
  │
  ├─ ProsodyPredictor.text_encoder(d_en, s, input_lengths, text_mask)
  │   └─ DurationEncoder with bidir LSTMs (ALL SPLIT) → d [1, 510, feat]
  │
  ├─ ProsodyPredictor._lstm (SPLIT bidir) → x [1, 510, feat]
  ├─ duration_proj(x) → duration [1, 510, 1]
  ├─ pred_dur = round(sigmoid(duration)/speed) → [510]
  │
  ├─ Alignment: pred_aln_trg [1, 510, max_align_frames=1536]
  │   valid_frames = cum_dur[-1] (clamped) ≈ 113
  │
  ├─ en = d @ pred_aln_trg → [1, feat, 1536]
  ├─ *** TRIM: en = en[:, :, :valid_frames] ***  ← KEY FIX
  │
  ├─ F0Ntrain (inline, operates on trimmed valid_frames only):
  │   ├─ shared LSTM (original bidir, no contamination since no padding)
  │   ├─ F0 blocks → f0_pred [valid_frames*2]
  │   └─ N blocks → n_pred [valid_frames*2]
  │
  ├─ TextEncoder(input_ids, input_lengths, text_mask) → t_en [1, feat, 510]
  ├─ asr = t_en @ pred_aln_trg → trimmed to [:, :, :valid_frames]
  │
  └─ Decoder(asr, f0_pred, n_pred, ref_s[:,:128])
      ├─ Generator → SineGen._f02sine (MANUAL LINEAR INTERP, not F.interpolate)
      └─ ISTFT → audio
```

## Key Numbers
- max_align_frames=1536 (for alignment matrix), but decoder only sees valid_frames
- SineGen.upsample_scale = 300 (= prod([10,6]) * 5 = upsample_rates * istft_hop_size)
- SAMPLES_PER_DURATION_STEP = 600
- Typical valid_frames ≈ 100-300 depending on text length

## Files
- **Conversion script**: `scripts/convert_kokoro82m_to_coreml.py`
- **Test harness**: `scripts/test_kokoro_mlpackage_local.py`
- **Working model**: `scripts/outputs/kokoro82m_split_bidir.mlpackage`
- **Test outputs**: `outputs/mlpkg_local_test/coreml.wav` + `pytorch.wav`
- **Original model**: `.venv/.../kokoro/model.py`
- **Original modules**: `.venv/.../kokoro/modules.py`
- **Decoder/Generator**: `.venv/.../kokoro/istftnet.py`

---

## Remaining Concerns

1. **Runtime warning**: `Failed to build the model execution plan` (error code -5) during coremltools save.
   Model still runs correctly via test harness on Mac (CPU_ONLY). May need testing on actual iOS device.

2. **Dynamic shapes in traced model**: The valid_frames trim creates dynamic tensor shapes
   downstream. torch.jit.trace handles some dynamic ops (aten::size, dynamic slices) but
   may bake others. Tested with one text — should test with multiple text lengths to verify.

3. **Quality gap**: corr=0.98, not 1.0. The remaining 2% difference comes from:
   - Export patches (deterministic noise vs torch.randn, floor vs %, etc.)
   - Manual interp vs F.interpolate (corr=0.99995 between them, negligible)
   - Float32 precision differences between PyTorch and CoreML runtime
