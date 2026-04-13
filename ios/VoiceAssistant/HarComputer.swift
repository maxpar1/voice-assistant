import Accelerate
import Foundation
import GameplayKit  // For deterministic Gaussian RNG

/// Computes the harmonic source features (har) for Kokoro's iSTFTNet vocoder.
///
/// This replaces the SineGen + CustomSTFT computation that was inside CoreML,
/// using Float64 precision for phase accumulation to eliminate the cumsum→atan2
/// precision cascade that caused audio degradation above ~8 seconds.
///
/// Pipeline: f0_pred → nearest upsample → SineGen (9 harmonics, UV mask + noise)
///           → l_linear + tanh → CustomSTFT (11-bin, 20-tap DFT) → har [22 × T_har]
final class HarComputer {
    // MARK: - SineGen Parameters
    private let samplingRate: Double = 24000.0
    private let upsampleScale: Int = 300
    private let harmonicNum: Int = 8  // 9 total (fundamental + 8 overtones)
    private let sineAmp: Double = 0.1
    private let noiseStd: Double = 0.003
    private let voicedThreshold: Double = 10.0

    // MARK: - SourceModule l_linear weights [1, 9] + bias [1]
    private let linearWeight: [Double]
    private let linearBias: Double

    // MARK: - CustomSTFT Parameters
    private let filterLength: Int = 20
    private let hopLength: Int = 5
    private let freqBins: Int = 11
    private let stftCenter: Bool = true

    // DFT kernel weights: [freqBins][filterLength]
    private let dftReal: [[Double]]
    private let dftImag: [[Double]]

    // MARK: - Deterministic RNG for noise generation
    private let rng: GKMersenneTwisterRandomSource

    init(noiseSeed: UInt64 = 42) {
        // l_linear weights from the trained model
        self.linearWeight = [
            -0.08154186606407166,
            -0.1851966679096222,
            -0.18263398110866547,
            -0.17837205529212952,
            -0.09873894602060318,
            0.0826403945684433,
            0.08743999153375626,
            -0.39068546891212463,
            -0.5477443337440491
        ]
        self.linearBias = -0.02945026010274887

        // Pre-compute DFT kernel weights (same as CustomSTFT.__init__)
        var realW = [[Double]](repeating: [Double](repeating: 0, count: filterLength), count: freqBins)
        var imagW = [[Double]](repeating: [Double](repeating: 0, count: filterLength), count: freqBins)

        // Build Hann window
        var window = [Double](repeating: 0, count: filterLength)
        for n in 0..<filterLength {
            window[n] = 0.5 * (1.0 - cos(2.0 * Double.pi * Double(n) / Double(filterLength)))
        }

        // Build windowed DFT matrix
        let nFFT = Double(filterLength)
        for k in 0..<freqBins {
            for n in 0..<filterLength {
                let angle = 2.0 * Double.pi * Double(k) * Double(n) / nFFT
                realW[k][n] = cos(angle) * window[n]
                imagW[k][n] = -sin(angle) * window[n]
            }
        }
        self.dftReal = realW
        self.dftImag = imagW

        // Deterministic RNG for Gaussian noise (different seed each call is fine)
        self.rng = GKMersenneTwisterRandomSource(seed: noiseSeed)
    }

    /// Compute har tensor from f0 prediction.
    ///
    /// - Parameter f0Pred: F0 values in Hz, shape [T_f0] (1D array, single batch)
    /// - Returns: har tensor as flat Float32 array in row-major [22, T_har] layout
    ///            and the T_har dimension
    func computeHar(f0Pred: [Float]) -> (data: [Float], channels: Int, frames: Int) {
        let totalHarmonics = harmonicNum + 1  // 9
        let scale = upsampleScale

        // Step 1: Upsample f0 using NEAREST-NEIGHBOR (matching nn.Upsample default)
        let T_f0 = f0Pred.count
        let T = T_f0 * scale
        var f0Up = [Double](repeating: 0, count: T)
        for i in 0..<T {
            f0Up[i] = Double(f0Pred[i / scale])
        }

        // Compute voiced/unvoiced mask at audio rate
        var uv = [Double](repeating: 0, count: T)
        for t in 0..<T {
            uv[t] = f0Up[t] > voicedThreshold ? 1.0 : 0.0
        }

        // Noise amplitude: voiced → noiseStd (0.003), unvoiced → sineAmp/3 (0.033)
        var noiseAmp = [Double](repeating: 0, count: T)
        for t in 0..<T {
            noiseAmp[t] = uv[t] * noiseStd + (1.0 - uv[t]) * (sineAmp / 3.0)
        }

        // Compute deterministic initial phases (matching _deterministic_uniform_pair)
        // u1 = frac(sin((batch_idx+1)*12.9898 + (harm_idx+1)*78.233) * 43758.5453)
        var initialPhase = [Double](repeating: 0, count: totalHarmonics)
        initialPhase[0] = 0.0  // fundamental always 0, set explicitly after loop
        for h in 0..<totalHarmonics {
            // Use Float32 arithmetic to match PyTorch's hash precision
            let seed_a = Float(1.0)  // batch_idx + 1 = 0 + 1
            let seed_b = Float(h + 1)  // harm_idx + 1
            let arg = seed_a * Float(12.9898) + seed_b * Float(78.233)
            let v = sin(arg) * Float(43758.5453)
            // torch.frac = x - trunc(x)
            initialPhase[h] = Double(v - Float(Int(v)))  // trunc via Int cast
        }
        initialPhase[0] = 0.0

        let N = T / scale
        guard N > 0 else {
            return (data: [Float](repeating: 0, count: 22), channels: 22, frames: 1)
        }

        // Step 2: Generate sine waves with phase accumulation in Float64
        var sineWaves = [[Double]](repeating: [Double](repeating: 0, count: T), count: totalHarmonics)

        for h in 0..<totalHarmonics {
            // Compute normalized frequencies for this harmonic
            var radValues = [Double](repeating: 0, count: T)
            for t in 0..<T {
                let freq = f0Up[t] * Double(h + 1)
                radValues[t] = freq / samplingRate
                radValues[t] = radValues[t] - floor(radValues[t])
            }
            radValues[0] += initialPhase[h]

            // Downsample T→N using align_corners=False linear interpolation
            var down = [Double](repeating: 0, count: N)
            let half = (Double(scale) - 1.0) / 2.0
            for i in 0..<N {
                let pos = Double(i) * Double(scale) + half
                let left = Int(pos)
                let right = min(left + 1, T - 1)
                let alpha = pos - Double(left)
                let leftClamped = min(left, T - 1)
                down[i] = radValues[leftClamped] + alpha * (radValues[right] - radValues[leftClamped])
            }

            // Cumsum over N steps (Float64 — no precision issue for ~2000 steps)
            let TWO_PI = 2.0 * Double.pi
            var phase = [Double](repeating: 0, count: N)
            var acc = 0.0
            for i in 0..<N {
                acc += down[i]
                phase[i] = acc * TWO_PI
            }

            // Upsample N→T using align_corners=False
            for t in 0..<T {
                let pos = max(0.0, (Double(t) + 0.5) / Double(scale) - 0.5)
                let left = Int(pos)
                let right = min(left + 1, N - 1)
                let leftClamped = min(left, N - 1)
                let alpha = pos - Double(left)
                let interpolated = phase[leftClamped] + alpha * (phase[right] - phase[leftClamped])
                let scaled = interpolated * Double(scale)
                let wrapped = scaled - floor(scaled / TWO_PI) * TWO_PI
                sineWaves[h][t] = sin(wrapped)
            }
        }

        // Step 3: Apply sine_amp, UV masking, and add Gaussian noise
        // sine_waves = sine_waves * sine_amp * uv + noise * noise_amp
        for h in 0..<totalHarmonics {
            for t in 0..<T {
                // UV mask: zero out sine for unvoiced frames
                sineWaves[h][t] *= sineAmp * uv[t]
                // Add Gaussian noise (Box-Muller from uniform pair)
                let gauss = gaussianNoise()
                sineWaves[h][t] += gauss * noiseAmp[t]
            }
        }

        // Step 4: l_linear + tanh (merge 9 harmonics → 1 channel)
        var harSource = [Double](repeating: 0, count: T)
        for t in 0..<T {
            var val = linearBias
            for h in 0..<totalHarmonics {
                val += sineWaves[h][t] * linearWeight[h]
            }
            harSource[t] = tanh(val)
        }

        // Step 5: CustomSTFT transform
        let padLen = stftCenter ? filterLength / 2 : 0
        let paddedLen = T + 2 * padLen
        var padded = [Double](repeating: 0, count: paddedLen)
        for i in 0..<padLen {
            padded[i] = harSource[0]
        }
        for i in 0..<T {
            padded[padLen + i] = harSource[i]
        }
        for i in 0..<padLen {
            padded[padLen + T + i] = harSource[T - 1]
        }

        let numFrames = max(0, (paddedLen - filterLength) / hopLength + 1)
        var magnitude = [[Double]](repeating: [Double](repeating: 0, count: numFrames), count: freqBins)
        var stftPhase = [[Double]](repeating: [Double](repeating: 0, count: numFrames), count: freqBins)

        for frame in 0..<numFrames {
            let base = frame * hopLength
            for k in 0..<freqBins {
                var re = 0.0
                var im = 0.0
                for n in 0..<filterLength {
                    let x = padded[base + n]
                    re += x * dftReal[k][n]
                    im += x * dftImag[k][n]
                }
                magnitude[k][frame] = sqrt(re * re + im * im + 1e-14)
                stftPhase[k][frame] = atan2(im, re)
            }
        }

        // Step 6: Concatenate [magnitude; phase] → har [22, numFrames]
        let channels = freqBins * 2  // 22
        var harData = [Float](repeating: 0, count: channels * numFrames)
        for k in 0..<freqBins {
            for f in 0..<numFrames {
                harData[k * numFrames + f] = Float(magnitude[k][f])
            }
        }
        for k in 0..<freqBins {
            for f in 0..<numFrames {
                harData[(freqBins + k) * numFrames + f] = Float(stftPhase[k][f])
            }
        }

        return (data: harData, channels: channels, frames: numFrames)
    }

    // MARK: - Gaussian noise via Box-Muller (from GameplayKit uniform RNG)

    private func gaussianNoise() -> Double {
        // Box-Muller: two uniform samples → one Gaussian sample
        let u1 = max(1e-7, min(Double(rng.nextUniform()), 1.0 - 1e-7))
        let u2 = Double(rng.nextUniform())
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)
    }
}
