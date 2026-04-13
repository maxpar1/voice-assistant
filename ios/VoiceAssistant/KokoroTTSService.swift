import AVFoundation
@preconcurrency import CoreML
import Darwin
import Foundation

enum KokoroTTSError: LocalizedError {
    case modelNotFound
    case assetNotFound(String)
    case unsupportedInput(String)
    case unsupportedOutput(String)
    case failedToCreateAudioBuffer

    var errorDescription: String? {
        switch self {
        case .modelNotFound:
            return "Kokoro models not found. Add `kokoro_acoustic.mlpackage` and `kokoro_decoder.mlpackage` to the app bundle."
        case .assetNotFound(let detail):
            return detail
        case .unsupportedInput(let summary):
            return "Kokoro model input signature is unsupported by the current app bridge. \(summary)"
        case .unsupportedOutput(let summary):
            return "Kokoro model output signature is unsupported by the current app bridge. \(summary)"
        case .failedToCreateAudioBuffer:
            return "Failed to create audio buffer for Kokoro output."
        }
    }
}

final class KokoroModelManager {
    private let fileManager = FileManager.default
    private let acousticBaseNames = ["kokoro_acoustic", "Kokoro_acoustic", "KokoroAcoustic"]
    private let decoderBaseNames = ["kokoro_decoder", "Kokoro_decoder", "KokoroDecoder"]

    private var appSupportDirectory: URL {
        let base = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        let dir = base.appendingPathComponent("Kokoro82M", isDirectory: true)
        if !fileManager.fileExists(atPath: dir.path) {
            try? fileManager.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        return dir
    }

    private var compiledAcousticURL: URL {
        appSupportDirectory.appendingPathComponent("KokoroAcoustic.mlmodelc", isDirectory: true)
    }

    private var compiledDecoderURL: URL {
        appSupportDirectory.appendingPathComponent("KokoroDecoder.mlmodelc", isDirectory: true)
    }

    private var documentsDirectory: URL? {
        fileManager.urls(for: .documentDirectory, in: .userDomainMask).first
    }

    func prepareTwoModelPipeline() -> (acoustic: MLModel, decoder: MLModel)? {
        guard let acousticModel = findAndLoadModel(
            baseNames: acousticBaseNames,
            compiledURL: compiledAcousticURL,
            signatureCheck: isAcousticSignature
        ) else {
            return nil
        }

        guard let decoderModel = findAndLoadModel(
            baseNames: decoderBaseNames,
            compiledURL: compiledDecoderURL,
            signatureCheck: isDecoderSignature
        ) else {
            return nil
        }

        return (acousticModel, decoderModel)
    }

    private func findAndLoadModel(
        baseNames: [String],
        compiledURL: URL,
        signatureCheck: (MLModel) -> Bool
    ) -> MLModel? {
        // 1. Try previously compiled model in app support
        if fileManager.fileExists(atPath: compiledURL.path) {
            if let loaded = try? loadModel(at: compiledURL), signatureCheck(loaded) {
                return loaded
            }
            try? fileManager.removeItem(at: compiledURL)
        }

        // 2. Try pre-compiled .mlmodelc in bundle
        for base in baseNames {
            if let url = Bundle.main.url(forResource: base, withExtension: "mlmodelc") {
                if let loaded = try? loadModel(at: url), signatureCheck(loaded) {
                    return loaded
                }
            }
        }

        // 3. Compile from .mlpackage (first run only — use autoreleasepool to free compiler memory)
        for base in baseNames {
            if let url = Bundle.main.url(forResource: base, withExtension: "mlpackage") {
                var compiledURL_ = compiledURL
                autoreleasepool {
                    compiledURL_ = (try? compileToURL(sourceURL: url, destURL: compiledURL)) ?? compiledURL
                }
                if let loaded = try? loadModel(at: compiledURL_), signatureCheck(loaded) {
                    return loaded
                }
                try? fileManager.removeItem(at: compiledURL)
            }
        }

        if let docs = documentsDirectory {
            for base in baseNames {
                let candidate = docs.appendingPathComponent("\(base).mlpackage")
                if fileManager.fileExists(atPath: candidate.path) {
                    var compiledURL_ = compiledURL
                    autoreleasepool {
                        compiledURL_ = (try? compileToURL(sourceURL: candidate, destURL: compiledURL)) ?? compiledURL
                    }
                    if let loaded = try? loadModel(at: compiledURL_), signatureCheck(loaded) {
                        return loaded
                    }
                    try? fileManager.removeItem(at: compiledURL)
                }
            }
        }

        return nil
    }

    private func loadModel(at url: URL) throws -> MLModel {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        return try MLModel(contentsOf: url, configuration: config)
    }

    private func compileToURL(sourceURL: URL, destURL: URL) throws -> URL {
        let tempCompiled = try MLModel.compileModel(at: sourceURL)
        if fileManager.fileExists(atPath: destURL.path) {
            try fileManager.removeItem(at: destURL)
        }
        try fileManager.copyItem(at: tempCompiled, to: destURL)
        return destURL
    }

    private func isAcousticSignature(_ model: MLModel) -> Bool {
        let inputs = Set(model.modelDescription.inputDescriptionsByName.keys)
        let outputs = Set(model.modelDescription.outputDescriptionsByName.keys)
        return inputs == Set(["input_ids", "ref_s", "speed", "text_length"])
            && outputs.contains("f0_pred") && outputs.contains("asr")
    }

    private func isDecoderSignature(_ model: MLModel) -> Bool {
        let inputs = Set(model.modelDescription.inputDescriptionsByName.keys)
        return inputs.contains("asr") && inputs.contains("har") && inputs.contains("f0_pred")
    }
}

private final class NativeEspeakBridge {
    enum BridgeError: LocalizedError {
        case noLibraryLoaded(String)
        case missingSymbol(String)
        case initFailed
        case voiceUnavailable(String)

        var errorDescription: String? {
            switch self {
            case .noLibraryLoaded(let detail):
                return "Unable to load a native espeak-ng library from bundled framework/resource paths. \(detail)"
            case .missingSymbol(let symbol):
                return "Native espeak library is missing required symbol: \(symbol)"
            case .initFailed:
                return "espeak_Initialize failed for all candidate data paths."
            case .voiceUnavailable(let voice):
                return "espeak voice '\(voice)' is unavailable in bundled espeak-ng data."
            }
        }
    }

    private typealias EspeakInitializeFn =
        @convention(c) (Int32, Int32, UnsafePointer<CChar>?, Int32) -> Int32
    private typealias EspeakSetVoiceByNameFn = @convention(c) (UnsafePointer<CChar>?) -> Int32
    private typealias EspeakTextToPhonemesFn =
        @convention(c) (UnsafeMutablePointer<UnsafePointer<CChar>?>?, Int32, Int32) -> UnsafePointer<CChar>?

    private let libraryHandle: UnsafeMutableRawPointer
    private let setVoiceByName: EspeakSetVoiceByNameFn
    private let textToPhonemesFn: EspeakTextToPhonemesFn

    init(
        candidateLibraryPaths: [String],
        candidateDataPaths: [String],
        voice: String
    ) throws {
        var loadedHandle: UnsafeMutableRawPointer?
        var failures: [String] = []
        for path in candidateLibraryPaths {
            guard FileManager.default.fileExists(atPath: path) else {
                failures.append("missing: \(path)")
                continue
            }
            if let handle = dlopen(path, RTLD_NOW | RTLD_LOCAL) {
                loadedHandle = handle
                break
            }
            let err = dlerror().map { String(cString: $0) } ?? "unknown dlopen error"
            failures.append("dlopen failed: \(path) (\(err))")
        }
        guard let libraryHandle = loadedHandle else {
            throw BridgeError.noLibraryLoaded(failures.joined(separator: " | "))
        }
        self.libraryHandle = libraryHandle

        guard let initSym = dlsym(libraryHandle, "espeak_Initialize") else {
            dlclose(libraryHandle)
            throw BridgeError.missingSymbol("espeak_Initialize")
        }
        guard let setVoiceSym = dlsym(libraryHandle, "espeak_SetVoiceByName") else {
            dlclose(libraryHandle)
            throw BridgeError.missingSymbol("espeak_SetVoiceByName")
        }
        guard let textToPhonemesSym = dlsym(libraryHandle, "espeak_TextToPhonemes") else {
            dlclose(libraryHandle)
            throw BridgeError.missingSymbol("espeak_TextToPhonemes")
        }

        let initialize = unsafeBitCast(initSym, to: EspeakInitializeFn.self)
        setVoiceByName = unsafeBitCast(setVoiceSym, to: EspeakSetVoiceByNameFn.self)
        textToPhonemesFn = unsafeBitCast(textToPhonemesSym, to: EspeakTextToPhonemesFn.self)

        let dataCandidates = candidateDataPaths + [""]
        var didInitialize = false
        for dataPath in dataCandidates {
            let sampleRate: Int32
            if dataPath.isEmpty {
                sampleRate = initialize(0x02, 0, nil, 0) // AUDIO_OUTPUT_SYNCHRONOUS
            } else {
                sampleRate = dataPath.withCString { cPath in
                    initialize(0x02, 0, cPath, 0) // AUDIO_OUTPUT_SYNCHRONOUS
                }
            }
            if sampleRate > 0 {
                didInitialize = true
                break
            }
        }
        guard didInitialize else {
            dlclose(libraryHandle)
            throw BridgeError.initFailed
        }

        let voiceStatus = voice.withCString { cVoice in
            setVoiceByName(cVoice)
        }
        guard voiceStatus == 0 else {
            dlclose(libraryHandle)
            throw BridgeError.voiceUnavailable(voice)
        }
    }

    deinit {
        dlclose(libraryHandle)
    }

    func phonemizeWord(_ text: String) -> String? {
        guard !text.isEmpty else { return nil }

        let cString = Array(text.utf8CString)
        let tieMode: Int32 = {
            let tieScalar = Int32("͡".unicodeScalars.first?.value ?? 0x0361)
            return 0x02 | (0x01 << 7) | (tieScalar << 8)
        }()

        return cString.withUnsafeBufferPointer { buffer in
            guard var cursor = buffer.baseAddress.map(UnsafePointer<CChar>.init) else {
                return nil
            }

            var chunks: [String] = []
            var guardCount = 0
            var lastAddress = Int(bitPattern: cursor)
            while true {
                guardCount += 1
                if guardCount > 10_000 {
                    break
                }

                var cursorPtr: UnsafePointer<CChar>? = cursor
                guard let outPtr = textToPhonemesFn(&cursorPtr, 1, tieMode) else {
                    break
                }
                chunks.append(String(cString: outPtr))

                guard let next = cursorPtr else {
                    break
                }
                let nextAddress = Int(bitPattern: next)
                if nextAddress == lastAddress {
                    break
                }
                lastAddress = nextAddress
                cursor = next

                if cursor.pointee == 0 {
                    break
                }
            }

            let merged = chunks.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
            return merged.isEmpty ? nil : merged
        }
    }
}

@MainActor
final class KokoroTTSService {
    private(set) var status: String = "Not prepared"
    private(set) var isPrepared: Bool = false

    private let modelManager = KokoroModelManager()
    private var model: MLModel?
    // Two-model pipeline: acoustic → HarComputer → decoder
    private var acousticModel: MLModel?
    private var decoderModel: MLModel?
    private var harComputer: HarComputer?

    private var vocabulary: [String: Int32] = [:]
    private var voiceEmbeddingPayloads: [String: Any] = [:]
    private let defaultVoiceID = "af_heart"
    // Keep timbre fixed for debugability and consistent UX.
    private let enforceSingleVoiceEmbedding = true
    private var didLogVoiceEmbeddingMode = false
    private var lowerPhonemeLexicon: [String: [String]] = [:]
    private var caseSensitivePhonemeLexicon: [String: [String]] = [:]
    private var phonemeLexiconLoadAttempted = false
    private var frontendAssetLoadAttempted = false
    private var frontendAssetLoadError: String?
    // Fail closed by default so we never silently degrade to heuristic fallback.
    private var frontendFallbackPolicy = "full_espeak_style_parity"
    private var frontendFallbackRules: [(from: String, to: String)] = []
    private var espeakOOVFallbackLexicon: [String: [String]] = [:]
    private var espeakOOVCacheInsertionOrder: [String] = []
    private let maxEspeakOOVCacheEntries = 4096
    private var nativeEspeakBridgeLoadAttempted = false
    private var nativeEspeakBridgeError: String?
    private var nativeEspeakBridge: NativeEspeakBridge?
    private var nativeEspeakBridgeRetryAfter: Date = .distantPast
    private var extractedEspeakDataPath: String?
    private var symbolWordMap: [String: String] = [
        "&": "and",
        "%": "percent",
        "+": "plus",
        "@": "at",
        "/": "slash",
    ]
    private let simpleContractionMap: [String: [String]] = [
        "can't": ["can", "not"],
        "cannot": ["can", "not"],
        "won't": ["will", "not"],
        "shan't": ["shall", "not"],
        "i'm": ["i", "am"],
        "you're": ["you", "are"],
        "we're": ["we", "are"],
        "they're": ["they", "are"],
        "it's": ["it", "is"],
        "that's": ["that", "is"],
        "there's": ["there", "is"],
        "here's": ["here", "is"],
        "what's": ["what", "is"],
        "who's": ["who", "is"],
        "let's": ["let", "us"],
        "i've": ["i", "have"],
        "you've": ["you", "have"],
        "we've": ["we", "have"],
        "they've": ["they", "have"],
        "i'll": ["i", "will"],
        "you'll": ["you", "will"],
        "we'll": ["we", "will"],
        "they'll": ["they", "will"],
    ]
    private let cardinalFormatter: NumberFormatter = {
        let formatter = NumberFormatter()
        formatter.locale = Locale(identifier: "en_US")
        formatter.numberStyle = .spellOut
        return formatter
    }()

    private let audioEngine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private var currentSampleRate: Double = 24000
    private let samplesPerDurationStepAt24k: Double = 600
    private let maxDecodedAudioSamplesPerChunk = 24_000 * 30
    private let maxDecodedPredDurEntries = 2048

    /// Set to true to cancel an in-progress streaming session.
    private var streamingCancelled = false
    /// The currently running streaming task, if any.
    private var streamingTask: Task<Void, Never>?
    private var isStrictEspeakParityMode: Bool {
        frontendFallbackPolicy == "full_espeak_style_parity"
    }

    init() {
        audioEngine.attach(playerNode)
        reconnectPlayer(sampleRate: currentSampleRate)
    }

    func prepareModelIfNeeded() throws {
        if model != nil {
            isPrepared = true
            status = "Ready"
            AppDiag.info("Kokoro", "Model already prepared")
            return
        }
        status = "Preparing model"

        guard let pair = modelManager.prepareTwoModelPipeline() else {
            throw KokoroTTSError.modelNotFound
        }

        acousticModel = pair.acoustic
        decoderModel = pair.decoder
        harComputer = HarComputer()
        model = pair.acoustic  // Used for input shape queries

        try loadVocabularyIfNeeded()
        loadPhonemeLexiconIfNeeded()
        prewarmNativeEspeakIfNeeded()
        let refDim = max(1, tensorLengthForInput(named: "ref_s", in: pair.acoustic, defaultValue: 256))
        _ = try resolveVoiceEmbedding(
            voiceID: defaultVoiceID,
            phonemeCount: 2,
            expectedDimension: refDim
        )
        isPrepared = true
        status = "Ready"
        AppDiag.info("Kokoro", "Model prepared (acoustic + HarComputer + decoder)")
    }

    func speak(text: String, volume: Float) throws {
        guard !text.isEmpty else { return }
        AppDiag.info("Kokoro", "speak() chars=\(text.count) volume=\(String(format: "%.2f", volume))")
        AppDiag.text("Kokoro", "speak.input", text)
        try prepareModelIfNeeded()
        guard let model else { throw KokoroTTSError.modelNotFound }

        let prediction = try predictKokoroTensorModel(text: text, model: model)
        AppDiag.info(
            "Kokoro",
            "prediction samples=\(prediction.samples.count) sample_rate=\(Int(prediction.sampleRate))"
        )
        try play(samples: prediction.samples, sampleRate: prediction.sampleRate, volume: volume)
        status = "Speaking"
    }

    func stop() {
        streamingCancelled = true
        streamingTask?.cancel()
        streamingTask = nil
        playerNode.stop()
        if audioEngine.isRunning {
            audioEngine.stop()
        }
        if isPrepared {
            status = "Ready"
        } else {
            status = "Not prepared"
        }
    }

    /// Begin a streaming TTS session. Returns an `AsyncStream` continuation
    /// that the caller uses to push sentences incrementally as they arrive.
    ///
    /// Sentences are generated and queued for playback immediately — the first
    /// sentence starts playing as soon as its audio is ready, while subsequent
    /// sentences are generated in the background and queued behind it.
    ///
    /// Call `continuation.finish()` when no more sentences will arrive.
    func startStreamingSession(volume: Float) throws -> AsyncStream<String>.Continuation {
        AppDiag.info("Kokoro", "startStreamingSession() volume=\(String(format: "%.2f", volume))")

        try prepareModelIfNeeded()
        guard let model else { throw KokoroTTSError.modelNotFound }

        streamingCancelled = false
        streamingTask?.cancel()
        status = "Speaking"

        let capturedModel = model
        let (stream, continuation) = AsyncStream<String>.makeStream()

        streamingTask = Task { [weak self] in
            var successCount = 0
            var sentenceIndex = 0

            for await sentence in stream {
                guard let self, !self.streamingCancelled else { break }
                sentenceIndex += 1

                let trimmed = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }

                AppDiag.info("Kokoro", "streaming sentence \(sentenceIndex) chars=\(trimmed.count)")
                AppDiag.text("Kokoro", "streaming.input[\(sentenceIndex)]", trimmed)

                do {
                    let prediction = try self.predictKokoroTensorModel(text: trimmed, model: capturedModel)

                    guard !self.streamingCancelled else { break }

                    let isFirst = (successCount == 0)
                    try self.playQueued(
                        samples: prediction.samples,
                        sampleRate: prediction.sampleRate,
                        volume: volume,
                        startPlayback: isFirst
                    )
                    successCount += 1
                    if isFirst {
                        AppDiag.info("Timing", "▶ first_audio_playing t=\(String(format: "%.3f", AppDiag.now))")
                    }
                } catch {
                    AppDiag.error("Kokoro", "streaming sentence \(sentenceIndex) failed: \(error.localizedDescription)")
                }

                await Task.yield()
            }

            // Stream ended — schedule a completion sentinel after the last buffer
            guard let self, !self.streamingCancelled else { return }
            if successCount > 0 {
                let totalSentences = successCount
                self.playerNode.scheduleBuffer(
                    self.makeSilenceBuffer(),
                    at: nil,
                    options: []
                ) { [weak self] in
                    Task { @MainActor in
                        guard let self else { return }
                        AppDiag.info("Audio", "streaming playback completed (\(totalSentences) sentences)")
                        if self.isPrepared {
                            self.status = "Ready"
                        }
                    }
                }
            } else if sentenceIndex > 0 {
                AppDiag.error("Kokoro", "All \(sentenceIndex) streaming sentences failed TTS generation")
                if self.isPrepared {
                    self.status = "Ready"
                }
            }
        }

        return continuation
    }

    /// Queue a single sentence's audio buffer onto playerNode without
    /// interrupting any already-queued buffers. Called from the streaming Task.
    private func playQueued(
        samples: [Float],
        sampleRate: Double,
        volume: Float,
        startPlayback: Bool
    ) throws {
        let sampleCount = samples.count
        let seconds = sampleRate > 0 ? Double(sampleCount) / sampleRate : 0
        AppDiag.info(
            "Audio",
            "queueBuffer samples=\(sampleCount) rate=\(Int(sampleRate)) sec=\(String(format: "%.2f", seconds)) first=\(startPlayback)"
        )

        if sampleRate != currentSampleRate {
            reconnectPlayer(sampleRate: sampleRate)
        }

        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)
        let frameCount = AVAudioFrameCount(sampleCount)
        guard let format, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw KokoroTTSError.failedToCreateAudioBuffer
        }
        buffer.frameLength = frameCount

        if let channelData = buffer.floatChannelData?[0] {
            for idx in 0..<sampleCount {
                channelData[idx] = samples[idx]
            }
        } else {
            throw KokoroTTSError.failedToCreateAudioBuffer
        }

        if !audioEngine.isRunning {
            try audioEngine.start()
        }

        playerNode.volume = min(max(volume, 0.0), 1.0)
        playerNode.scheduleBuffer(buffer, at: nil, options: [])

        if startPlayback {
            playerNode.play()
        }
    }

    private func predictKokoroTensorModel(text: String, model: MLModel) throws -> (samples: [Float], sampleRate: Double) {
        let feT0 = CFAbsoluteTimeGetCurrent()
        try loadVocabularyIfNeeded()
        loadPhonemeLexiconIfNeeded()
        let phonemeTokens = try makePhonemeTokens(text: text)
        let feT1 = CFAbsoluteTimeGetCurrent()
        AppDiag.info("Timing", "▶ frontend phonemize=\(String(format: "%.3f", feT1-feT0))s tokens=\(phonemeTokens.count)")

        let tokenShape = resolvedShape(
            forInputNamed: "input_ids",
            in: model,
            fallback: [1, 510]
        )
        let tokenWindow = max(1, tokenShape.last?.intValue ?? 510)
        let modelTokenLimit = max(1, tokenWindow - 2)

        guard let acousticModel, let decoderModel, let harComputer else {
            throw KokoroTTSError.modelNotFound
        }

        let tokenIDs = makeTokenIDs(fromPhonemes: Array(phonemeTokens.prefix(modelTokenLimit)))
        AppDiag.info(
            "Frontend",
            "single-pass phoneme_tokens=\(phonemeTokens.count) token_window=\(tokenWindow)"
        )
        let prediction = try runTwoModelPrediction(
            tokenIDs: tokenIDs,
            tokenWindow: tokenWindow,
            acoustic: acousticModel,
            decoder: decoderModel,
            harComputer: harComputer,
            tokenShape: tokenShape
        )
        return (prediction.samples, prediction.sampleRate)
    }

    /// Two-model pipeline: acoustic → HarComputer (Float64) → decoder.
    /// Eliminates the SineGen precision cascade that degrades long audio.
    private func runTwoModelPrediction(
        tokenIDs: [Int32],
        tokenWindow: Int,
        acoustic: MLModel,
        decoder: MLModel,
        harComputer: HarComputer,
        tokenShape: [NSNumber]
    ) throws -> (samples: [Float], sampleRate: Double, hitAudioCap: Bool, predDur: [Int]) {
        let paddedTokenIDs = Array(tokenIDs.prefix(tokenWindow))
            + Array(repeating: Int32(0), count: max(0, tokenWindow - min(tokenIDs.count, tokenWindow)))
        let trueTokenCount = min(tokenIDs.count, tokenWindow)

        // Build acoustic model inputs
        let inputIDsArray = try makeMultiArray(
            shape: tokenShape,
            dataType: acoustic.modelDescription.inputDescriptionsByName["input_ids"]?
                .multiArrayConstraint?.dataType ?? .int32,
            values: paddedTokenIDs.map(Double.init),
            defaultValue: 0
        )
        let refShape = resolvedShape(forInputNamed: "ref_s", in: acoustic, fallback: [1, 256])
        let refDim = max(1, refShape.last?.intValue ?? 256)
        let referenceVector = try resolveVoiceEmbedding(
            voiceID: defaultVoiceID,
            phonemeCount: trueTokenCount,
            expectedDimension: refDim
        )
        let refArray = try makeMultiArray(
            shape: refShape,
            dataType: acoustic.modelDescription.inputDescriptionsByName["ref_s"]?
                .multiArrayConstraint?.dataType ?? .float32,
            values: referenceVector.map(Double.init),
            defaultValue: 0
        )
        let speedShape = resolvedShape(forInputNamed: "speed", in: acoustic, fallback: [1])
        let speedArray = try makeMultiArray(
            shape: speedShape,
            dataType: acoustic.modelDescription.inputDescriptionsByName["speed"]?
                .multiArrayConstraint?.dataType ?? .float32,
            values: [1.0],
            defaultValue: 1.0
        )
        let lengthShape = resolvedShape(forInputNamed: "text_length", in: acoustic, fallback: [1])
        let lengthArray = try makeMultiArray(
            shape: lengthShape,
            dataType: acoustic.modelDescription.inputDescriptionsByName["text_length"]?
                .multiArrayConstraint?.dataType ?? .int32,
            values: [Double(trueTokenCount)],
            defaultValue: 0
        )

        // Step 1: Run acoustic model
        let ttsT0 = CFAbsoluteTimeGetCurrent()
        let acousticProvider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: inputIDsArray),
            "ref_s": MLFeatureValue(multiArray: refArray),
            "speed": MLFeatureValue(multiArray: speedArray),
            "text_length": MLFeatureValue(multiArray: lengthArray),
        ])
        let acousticOutput = try acoustic.prediction(from: acousticProvider)
        let ttsT1 = CFAbsoluteTimeGetCurrent()

        guard let f0Array = acousticOutput.featureValue(for: "f0_pred")?.multiArrayValue,
              let asrArray = acousticOutput.featureValue(for: "asr")?.multiArrayValue,
              let nArray = acousticOutput.featureValue(for: "n_pred")?.multiArrayValue,
              let refDecArray = acousticOutput.featureValue(for: "ref_s_dec")?.multiArrayValue else {
            throw KokoroTTSError.unsupportedOutput("Acoustic model missing required outputs (f0_pred, asr, n_pred, ref_s_dec)")
        }

        let predDur = extractPredDurations(from: acousticOutput, maxCount: trueTokenCount)
        let audioLenSamples: Int
        if let alenArray = acousticOutput.featureValue(for: "audio_length_samples")?.multiArrayValue,
           alenArray.count > 0 {
            audioLenSamples = Int(truncating: alenArray[0])
        } else {
            let estimated = estimatedSampleCountFromPredDur(predDur, sampleRate: 24000)
            audioLenSamples = estimated > 0 ? estimated : 0
        }

        // Step 2: Trim tensors to valid length (reduces HarComputer memory from ~750 MB padded to proportional to actual utterance)
        let validAlignFrames = audioLenSamples > 0 ? audioLenSamples / 300 : 0
        let validF0Frames = validAlignFrames * 2

        // Extract f0_pred as [Float], trimmed to valid frames
        let fullF0Count = f0Array.count
        let trimmedF0Count = (validF0Frames > 0 && validF0Frames < fullF0Count) ? validF0Frames : fullF0Count
        var f0Floats = [Float](repeating: 0, count: trimmedF0Count)
        if f0Array.dataType == .float32 {
            let f0Ptr = f0Array.dataPointer.bindMemory(to: Float.self, capacity: fullF0Count)
            for i in 0..<trimmedF0Count { f0Floats[i] = f0Ptr[i] }
        } else {
            for i in 0..<trimmedF0Count { f0Floats[i] = Float(truncating: f0Array[i]) }
        }

        // Build trimmed MLMultiArrays for decoder inputs when we have a valid trim length
        let trimmedAsrArray: MLMultiArray
        let trimmedF0Array: MLMultiArray
        let trimmedNArray: MLMultiArray
        if validAlignFrames > 0, validAlignFrames < asrArray.shape.last!.intValue {
            // asr shape: [1, C, T] — trim T dimension
            let asrChannels = asrArray.shape.count >= 2 ? asrArray.shape[asrArray.shape.count - 2].intValue : 1
            trimmedAsrArray = try MLMultiArray(shape: [1, NSNumber(value: asrChannels), NSNumber(value: validAlignFrames)], dataType: asrArray.dataType)
            let srcAsr = asrArray.dataPointer.bindMemory(to: Float.self, capacity: asrArray.count)
            let dstAsr = trimmedAsrArray.dataPointer.bindMemory(to: Float.self, capacity: trimmedAsrArray.count)
            let fullT = asrArray.shape.last!.intValue
            for c in 0..<asrChannels {
                for t in 0..<validAlignFrames {
                    dstAsr[c * validAlignFrames + t] = srcAsr[c * fullT + t]
                }
            }

            // f0_pred shape: [1, 1, T_f0] — trim to validF0Frames
            trimmedF0Array = try MLMultiArray(shape: [1, 1, NSNumber(value: trimmedF0Count)], dataType: f0Array.dataType)
            let srcF0 = f0Array.dataPointer.bindMemory(to: Float.self, capacity: fullF0Count)
            let dstF0 = trimmedF0Array.dataPointer.bindMemory(to: Float.self, capacity: trimmedF0Count)
            for i in 0..<trimmedF0Count { dstF0[i] = srcF0[i] }

            // n_pred shape: [1, 1, T] — trim T dimension
            let fullNT = nArray.shape.last!.intValue
            let trimmedNT = min(validAlignFrames, fullNT)
            trimmedNArray = try MLMultiArray(shape: [1, 1, NSNumber(value: trimmedNT)], dataType: nArray.dataType)
            let srcN = nArray.dataPointer.bindMemory(to: Float.self, capacity: nArray.count)
            let dstN = trimmedNArray.dataPointer.bindMemory(to: Float.self, capacity: trimmedNT)
            for i in 0..<trimmedNT { dstN[i] = srcN[i] }

            AppDiag.info("Trim", "f0: \(fullF0Count)→\(trimmedF0Count)  asr_T: \(fullT)→\(validAlignFrames)  n_T: \(fullNT)→\(trimmedNT)")
        } else {
            trimmedAsrArray = asrArray
            trimmedF0Array = f0Array
            trimmedNArray = nArray
        }

        // Step 3: Compute har using Float64 HarComputer (no precision loss)
        let ttsT2 = CFAbsoluteTimeGetCurrent()
        let harResult = harComputer.computeHar(f0Pred: f0Floats)
        let ttsT3 = CFAbsoluteTimeGetCurrent()
        AppDiag.info("HarComputer", "f0_frames=\(trimmedF0Count) har_channels=\(harResult.channels) har_frames=\(harResult.frames)")

        // Step 4: Build decoder inputs
        // har: [1, 22, T_har]
        let harArray = try MLMultiArray(shape: [1, NSNumber(value: harResult.channels), NSNumber(value: harResult.frames)], dataType: .float32)
        let harDst = harArray.dataPointer.bindMemory(to: Float.self, capacity: harResult.data.count)
        for i in 0..<harResult.data.count { harDst[i] = harResult.data[i] }

        let decoderProvider = try MLDictionaryFeatureProvider(dictionary: [
            "asr": MLFeatureValue(multiArray: trimmedAsrArray),
            "f0_pred": MLFeatureValue(multiArray: trimmedF0Array),
            "n_pred": MLFeatureValue(multiArray: trimmedNArray),
            "ref_s_dec": MLFeatureValue(multiArray: refDecArray),
            "har": MLFeatureValue(multiArray: harArray),
        ])

        // Step 5: Run decoder model
        let ttsT4 = CFAbsoluteTimeGetCurrent()
        let decoderOutput = try decoder.prediction(from: decoderProvider)
        let ttsT5 = CFAbsoluteTimeGetCurrent()
        guard let audioArray = decoderOutput.featureValue(for: "audio")?.multiArrayValue else {
            throw KokoroTTSError.unsupportedOutput("Decoder model missing 'audio' output")
        }

        if audioArray.count > maxDecodedAudioSamplesPerChunk {
            throw KokoroTTSError.unsupportedOutput(
                "Audio tensor too large (\(audioArray.count) samples > \(maxDecodedAudioSamplesPerChunk)); refusing to decode to avoid OOM."
            )
        }

        let sampleRate: Double = 24000
        let decodeCap = min(audioArray.count, maxDecodedAudioSamplesPerChunk)
        var trimmedCount = audioLenSamples > 0 ? min(audioLenSamples, decodeCap) : decodeCap
        trimmedCount = max(0, min(trimmedCount, decodeCap))
        let samples = flattenToFloatArray(audioArray, maxCount: trimmedCount)

        let hitAudioCap = audioLenSamples > 0 && decodeCap > 0 && trimmedCount >= Int(Double(decodeCap) * 0.995)
        if hitAudioCap {
            AppDiag.warn("Frontend", "two-model chunk at audio cap trimmed_count=\(trimmedCount) cap=\(decodeCap)")
        }
        AppDiag.info("Timing", "▶ tts_pipeline acoustic=\(String(format: "%.3f", ttsT1-ttsT0))s har=\(String(format: "%.3f", ttsT3-ttsT2))s decoder=\(String(format: "%.3f", ttsT5-ttsT4))s total=\(String(format: "%.3f", ttsT5-ttsT0))s")
        return (samples, sampleRate, hitAudioCap, predDur)
    }

    private func modelIOSummary(for model: MLModel) -> String {
        let inputSummary = model.modelDescription.inputDescriptionsByName
            .map { key, value in "\(key):\(value.type.rawValue)" }
            .sorted()
            .joined(separator: ", ")
        let outputSummary = model.modelDescription.outputDescriptionsByName
            .map { key, value in "\(key):\(value.type.rawValue)" }
            .sorted()
            .joined(separator: ", ")
        return "Inputs[\(inputSummary)] Outputs[\(outputSummary)]"
    }

    private func extractFirstMultiArray(from provider: MLFeatureProvider) -> MLMultiArray? {
        for key in provider.featureNames {
            if let value = provider.featureValue(for: key), value.type == .multiArray {
                return value.multiArrayValue
            }
        }
        return nil
    }

    private func trimSampleCount(from provider: MLFeatureProvider, maxCount: Int) -> Int {
        guard let lengthValue = provider.featureValue(for: "audio_length_samples") else {
            return maxCount
        }

        let parsedLength: Int
        switch lengthValue.type {
        case .int64:
            parsedLength = Int(lengthValue.int64Value)
        case .double:
            parsedLength = Int(lengthValue.doubleValue)
        case .multiArray:
            if let array = lengthValue.multiArrayValue, array.count > 0 {
                parsedLength = array[0].intValue
            } else {
                parsedLength = 0
            }
        default:
            parsedLength = 0
        }

        guard parsedLength > 0 else { return maxCount }
        return min(maxCount, parsedLength)
    }

    private func extractPredDurations(from provider: MLFeatureProvider, maxCount: Int) -> [Int] {
        guard let value = provider.featureValue(for: "pred_dur") else {
            return []
        }

        var durations: [Int] = []
        switch value.type {
        case .multiArray:
            guard let array = value.multiArrayValue else { return [] }
            let decodeCount = max(1, min(maxCount > 0 ? maxCount : maxDecodedPredDurEntries, maxDecodedPredDurEntries))
            switch array.dataType {
            case .int32:
                durations = flattenToIntArray(array, maxCount: decodeCount).map { max(0, $0) }
            default:
                durations = flattenToFloatArray(array, maxCount: decodeCount).map { max(0, Int(round(Double($0)))) }
            }
        case .int64:
            durations = [max(0, Int(value.int64Value))]
        case .double:
            durations = [max(0, Int(round(value.doubleValue)))]
        default:
            durations = []
        }

        if maxCount > 0, durations.count > maxCount {
            durations = Array(durations.prefix(maxCount))
        }
        return durations
    }

    private func estimatedSampleCountFromPredDur(_ durations: [Int], sampleRate: Double) -> Int {
        guard !durations.isEmpty else { return 0 }
        let units = durations.reduce(0, +)
        guard units > 0 else { return 0 }
        let scaledStep = samplesPerDurationStepAt24k * (sampleRate / 24000.0)
        return max(0, Int(round(Double(units) * scaledStep)))
    }

    private func makeMultiArray(
        shape: [NSNumber],
        dataType: MLMultiArrayDataType,
        values: [Double],
        defaultValue: Double
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape, dataType: dataType)
        for idx in 0..<array.count {
            let value = idx < values.count ? values[idx] : defaultValue
            array[idx] = NSNumber(value: value)
        }
        return array
    }

    private func resolvedShape(forInputNamed name: String, in model: MLModel, fallback: [Int]) -> [NSNumber] {
        guard let rawShape = model.modelDescription.inputDescriptionsByName[name]?
            .multiArrayConstraint?.shape, !rawShape.isEmpty else {
            return fallback.map { NSNumber(value: max(1, $0)) }
        }

        var resolved: [NSNumber] = []
        resolved.reserveCapacity(rawShape.count)
        for (index, dim) in rawShape.enumerated() {
            let rawValue = dim.intValue
            if rawValue > 0 {
                resolved.append(NSNumber(value: rawValue))
            } else if index < fallback.count {
                resolved.append(NSNumber(value: max(1, fallback[index])))
            } else {
                resolved.append(NSNumber(value: 1))
            }
        }
        return resolved
    }

    private func tensorLengthForInput(named inputName: String, in model: MLModel, defaultValue: Int) -> Int {
        let shape = resolvedShape(forInputNamed: inputName, in: model, fallback: [1, defaultValue])
        return max(1, shape.last?.intValue ?? defaultValue)
    }

    private func makeTokenIDs(fromPhonemes phonemeTokens: [String]) -> [Int32] {
        var tokenIDs: [Int32] = [0]
        tokenIDs.reserveCapacity(phonemeTokens.count + 2)
        for token in phonemeTokens {
            if let tokenID = vocabulary[token] {
                tokenIDs.append(tokenID)
            }
        }

        // Keep each chunk valid even when phoneme mapping is sparse.
        if tokenIDs.count == 1 {
            if let pause = vocabulary["."] {
                tokenIDs.append(pause)
            } else if let schwa = vocabulary["ə"] {
                tokenIDs.append(schwa)
            }
        }

        tokenIDs.append(0)
        return tokenIDs
    }

    private func makePhonemeTokenIDs(text: String) throws -> [Int32] {
        let phonemeTokens = try makePhonemeTokens(text: text)
        return makeTokenIDs(fromPhonemes: phonemeTokens)
    }

    private func makePhonemeTokens(text: String) throws -> [String] {
        let normalized = text
            .replacingOccurrences(of: "\u{2018}", with: "'")
            .replacingOccurrences(of: "\u{2019}", with: "'")
            .replacingOccurrences(of: "\u{201C}", with: "\"")
            .replacingOccurrences(of: "\u{201D}", with: "\"")
            .replacingOccurrences(of: "\u{2010}", with: "-") // hyphen
            .replacingOccurrences(of: "\u{2011}", with: "-") // non-breaking hyphen
            .replacingOccurrences(of: "\u{2012}", with: "-") // figure dash
            .replacingOccurrences(of: "\u{2013}", with: "-") // en dash
            .replacingOccurrences(of: "\u{2212}", with: "-") // minus sign
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard !normalized.isEmpty else { return [] }
        AppDiag.info("Frontend", "normalize chars_in=\(text.count) chars_norm=\(normalized.count)")
        AppDiag.text("Frontend", "normalize.output", normalized)

        var tokens: [String] = []
        var currentWord = ""
        var unresolvedWords: [String] = []

        func appendSpaceIfNeeded() {
            if !tokens.isEmpty, tokens.last != " " {
                tokens.append(" ")
            }
        }

        func appendPunctuation(_ symbol: String) {
            if tokens.last == " " {
                tokens.removeLast()
            }
            tokens.append(symbol)
        }

        func appendWord(_ word: String) {
            guard !word.isEmpty else { return }
            // Ignore standalone punctuation-like fragments so strict parity
            // errors focus on real lexical OOVs.
            if word.allSatisfy({ $0 == "-" || $0 == "'" || $0 == "_" }) {
                return
            }
            let resolved = resolveWordToPhonemes(word)
            if resolved.isEmpty {
                unresolvedWords.append(word)
                return
            }
            if !tokens.isEmpty, tokens.last != " " {
                tokens.append(" ")
            }
            tokens.append(contentsOf: resolved)
        }

        for char in normalized {
            if isWordCharacter(char) {
                currentWord.append(char)
                continue
            }

            appendWord(currentWord)
            currentWord = ""

            if char.isWhitespace {
                appendSpaceIfNeeded()
                continue
            }

            let symbol = String(char)
            if vocabulary[symbol] != nil {
                appendPunctuation(symbol)
            }
        }

        appendWord(currentWord)
        while tokens.last == " " {
            tokens.removeLast()
        }
        while tokens.first == " " {
            tokens.removeFirst()
        }
        if isStrictEspeakParityMode, !unresolvedWords.isEmpty {
            let unique = Array(Set(unresolvedWords.map { $0.lowercased() })).sorted()
            let preview = unique.prefix(8).joined(separator: ", ")
            let overflow = max(0, unique.count - 8)
            let suffix = overflow > 0 ? " (+\(overflow) more)" : ""
            let nativeHint = nativeEspeakBridgeError.map { " Native espeak error: \($0)" } ?? ""
            AppDiag.error("Frontend", "strict unresolved words count=\(unique.count): \(preview)\(suffix)")
            throw KokoroTTSError.unsupportedInput(
                "Frontend policy requires espeak-parity fallback, but no local OOV mapping exists for: \(preview)\(suffix). Add `espeak_oov_cache.us.json` (or `espeak_oov_cache.json`) in `kokoro_assets/frontend_assets`, or embed native espeak-ng data/runtime in the app.\(nativeHint)"
            )
        }
        AppDiag.info("Frontend", "tokenization output_tokens=\(tokens.count)")
        return tokens
    }

    private func isWordCharacter(_ char: Character) -> Bool {
        if char == "'" || char == "-" {
            return true
        }
        return char.unicodeScalars.allSatisfy { CharacterSet.alphanumerics.contains($0) }
    }

    private func resolveWordToPhonemes(_ word: String) -> [String] {
        resolveWordToPhonemes(word, depth: 0)
    }

    private func resolveWordToPhonemes(_ word: String, depth: Int) -> [String] {
        guard depth <= 4 else { return [] }

        let normalized = word
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\u{2019}", with: "'")
        guard !normalized.isEmpty else { return [] }

        if let direct = lookupLexiconPhonemes(normalized) {
            return direct
        }

        let lowered = normalized.lowercased()
        if let directLower = lookupLexiconPhonemes(lowered) {
            return directLower
        }
        if let fallbackLexicon = espeakOOVFallbackLexicon[lowered] {
            return fallbackLexicon
        }

        if let symbolWord = symbolWordMap[normalized],
           let resolved = resolveWordSequence([symbolWord], depth: depth + 1) {
            return resolved
        }

        if let expanded = expandContraction(lowered),
           let resolved = resolveWordSequence(expanded, depth: depth + 1) {
            return resolved
        }

        if let numberWords = spellOutNumericToken(lowered),
           let resolved = resolveWordSequence(numberWords, depth: depth + 1) {
            return resolved
        }

        let subwords = splitTokenParts(lowered)
        if subwords.count > 1,
           let resolved = resolveWordSequence(subwords, depth: depth + 1) {
            return resolved
        }

        let shouldSpellAsAcronym = isLikelyAcronymOrIdentifier(normalized)
        if shouldSpellAsAcronym {
            let acronym = spellOutByCharacters(normalized, useUppercaseLetters: true)
            if !acronym.isEmpty {
                return acronym
            }
        }

        if let nativeResolved = resolveViaNativeEspeakFallback(lowered) {
            return nativeResolved
        }
        if isStrictEspeakParityMode {
            return []
        }

        let approximated = approximateEnglishPhonemes(lowered)
        if !approximated.isEmpty {
            return approximated
        }

        let literalFallback = literalGraphemeFallback(lowered)
        if !literalFallback.isEmpty {
            return literalFallback
        }

        let spelled = spellOutByCharacters(lowered, useUppercaseLetters: false)
        if !spelled.isEmpty {
            return spelled
        }

        return []
    }

    private func isLikelyAcronymOrIdentifier(_ token: String) -> Bool {
        let cleaned = token.replacingOccurrences(of: "'", with: "")
        guard cleaned.count > 1 else { return false }

        var hasDigit = false
        var hasUpper = false
        var hasLower = false

        for scalar in cleaned.unicodeScalars {
            if CharacterSet.decimalDigits.contains(scalar) {
                hasDigit = true
                continue
            }
            if CharacterSet.uppercaseLetters.contains(scalar) {
                hasUpper = true
                continue
            }
            if CharacterSet.lowercaseLetters.contains(scalar) {
                hasLower = true
            }
        }

        if hasDigit {
            return true
        }
        if hasUpper && !hasLower {
            return true
        }
        if cleaned.contains("_") || cleaned.contains("-") {
            return true
        }
        return false
    }

    private func approximateEnglishPhonemes(_ lowered: String) -> [String] {
        guard !lowered.isEmpty else { return [] }
        let letters = lowered.filter { $0.isLetter }
        guard !letters.isEmpty, letters.count == lowered.count else { return [] }

        let chars = Array(letters)
        var out: [String] = []
        var i = 0

        func appendToken(_ token: String) {
            if vocabulary[token] != nil {
                out.append(token)
            }
        }

        func appendTokens(_ tokens: [String]) {
            for token in tokens {
                appendToken(token)
            }
        }

        func matches(_ pattern: String, at index: Int) -> Bool {
            let p = Array(pattern)
            guard index + p.count <= chars.count else { return false }
            for offset in 0..<p.count where chars[index + offset] != p[offset] {
                return false
            }
            return true
        }

        func isFrontVowel(_ char: Character?) -> Bool {
            guard let char else { return false }
            return char == "e" || char == "i" || char == "y"
        }

        while i < chars.count {
            if matches("tion", at: i) {
                appendTokens(["ʃ", "ə", "n"])
                i += 4
                continue
            }
            if matches("sion", at: i) {
                appendTokens(["ʒ", "ə", "n"])
                i += 4
                continue
            }
            if matches("ture", at: i) {
                appendTokens(["ʧ", "ɚ"])
                i += 4
                continue
            }
            if matches("igh", at: i) {
                appendToken("I")
                i += 3
                continue
            }
            if matches("dge", at: i) {
                appendToken("ʤ")
                i += 3
                continue
            }
            if matches("tch", at: i) {
                appendToken("ʧ")
                i += 3
                continue
            }

            if matches("ch", at: i) {
                appendToken("ʧ")
                i += 2
                continue
            }
            if matches("sh", at: i) {
                appendToken("ʃ")
                i += 2
                continue
            }
            if matches("ph", at: i) {
                appendToken("f")
                i += 2
                continue
            }
            if matches("ng", at: i) {
                appendToken("ŋ")
                i += 2
                continue
            }
            if matches("th", at: i) {
                appendToken("θ")
                i += 2
                continue
            }
            if matches("qu", at: i) {
                appendTokens(["k", "w"])
                i += 2
                continue
            }
            if matches("ck", at: i) {
                appendToken("k")
                i += 2
                continue
            }
            if matches("wh", at: i) {
                appendToken("w")
                i += 2
                continue
            }
            if i == 0, matches("wr", at: i) {
                appendToken("ɹ")
                i += 2
                continue
            }
            if i == 0, matches("kn", at: i) {
                appendToken("n")
                i += 2
                continue
            }
            if matches("ee", at: i) || matches("ea", at: i) {
                appendToken("i")
                i += 2
                continue
            }
            if matches("oo", at: i) {
                appendToken("u")
                i += 2
                continue
            }
            if matches("ai", at: i) || matches("ay", at: i) {
                appendToken("A")
                i += 2
                continue
            }
            if matches("oi", at: i) || matches("oy", at: i) {
                appendToken("Y")
                i += 2
                continue
            }
            if matches("oa", at: i) {
                appendToken("O")
                i += 2
                continue
            }
            if matches("ou", at: i) || matches("ow", at: i) {
                appendToken("W")
                i += 2
                continue
            }
            if i == chars.count - 2, matches("er", at: i) {
                appendToken("ɚ")
                i += 2
                continue
            }
            if i == chars.count - 2, matches("ar", at: i) {
                appendTokens(["ɑ", "ɹ"])
                i += 2
                continue
            }
            if i == chars.count - 2, matches("or", at: i) {
                appendTokens(["ɔ", "ɹ"])
                i += 2
                continue
            }
            if i == chars.count - 2, (matches("ir", at: i) || matches("ur", at: i)) {
                appendTokens(["ɜ", "ɹ"])
                i += 2
                continue
            }

            let char = chars[i]
            let next = i + 1 < chars.count ? chars[i + 1] : nil

            switch char {
            case "a":
                appendToken(i == chars.count - 1 ? "ə" : "æ")
            case "b":
                appendToken("b")
            case "c":
                appendToken(isFrontVowel(next) ? "s" : "k")
            case "d":
                appendToken("d")
            case "e":
                if i != chars.count - 1 {
                    appendToken("ɛ")
                }
            case "f":
                appendToken("f")
            case "g":
                appendToken(isFrontVowel(next) ? "ʤ" : "ɡ")
            case "h":
                appendToken("h")
            case "i":
                appendToken("ɪ")
            case "j":
                appendToken("ʤ")
            case "k":
                appendToken("k")
            case "l":
                appendToken("l")
            case "m":
                appendToken("m")
            case "n":
                appendToken("n")
            case "o":
                appendToken("o")
            case "p":
                appendToken("p")
            case "q":
                appendToken("k")
            case "r":
                appendToken("ɹ")
            case "s":
                appendToken("s")
            case "t":
                appendToken("t")
            case "u":
                appendToken("ʌ")
            case "v":
                appendToken("v")
            case "w":
                appendToken("w")
            case "x":
                appendTokens(["k", "s"])
            case "y":
                if i == 0 {
                    appendToken("j")
                } else if i == chars.count - 1 {
                    appendToken("i")
                } else {
                    appendToken("ɪ")
                }
            case "z":
                appendToken("z")
            default:
                break
            }

            i += 1
        }

        return out
    }

    private func literalGraphemeFallback(_ lowered: String) -> [String] {
        var out: [String] = []
        for char in lowered {
            if char == "'" || char == "-" || char == "_" {
                continue
            }
            if char == "g", vocabulary["ɡ"] != nil {
                out.append("ɡ")
                continue
            }
            let token = String(char)
            if vocabulary[token] != nil {
                out.append(token)
            }
        }
        return out
    }

    private func lookupLexiconPhonemes(_ word: String) -> [String]? {
        if let exact = caseSensitivePhonemeLexicon[word], !exact.isEmpty {
            return exact
        }

        let lowered = word.lowercased()
        if let lower = lowerPhonemeLexicon[lowered], !lower.isEmpty {
            return lower
        }

        if let lowerInCase = caseSensitivePhonemeLexicon[lowered], !lowerInCase.isEmpty {
            return lowerInCase
        }
        return nil
    }

    private func resolveWordSequence(_ words: [String], depth: Int) -> [String]? {
        var chunks: [[String]] = []
        chunks.reserveCapacity(words.count)
        for word in words {
            let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let resolved = resolveWordToPhonemes(trimmed, depth: depth)
            guard !resolved.isEmpty else { return nil }
            chunks.append(resolved)
        }
        guard !chunks.isEmpty else { return nil }
        return mergePhonemeChunks(chunks)
    }

    private func mergePhonemeChunks(_ chunks: [[String]]) -> [String] {
        var merged: [String] = []
        for chunk in chunks {
            if !merged.isEmpty {
                merged.append(" ")
            }
            merged.append(contentsOf: chunk)
        }
        return merged
    }

    private func expandContraction(_ lowered: String) -> [String]? {
        if let known = simpleContractionMap[lowered] {
            return known
        }

        if lowered.hasSuffix("n't"), lowered.count > 3 {
            let root = String(lowered.dropLast(3))
            if root == "wo" {
                return ["will", "not"]
            }
            if root == "ca" {
                return ["can", "not"]
            }
            return [root, "not"]
        }
        if lowered.hasSuffix("'re"), lowered.count > 3 {
            return [String(lowered.dropLast(3)), "are"]
        }
        if lowered.hasSuffix("'ve"), lowered.count > 3 {
            return [String(lowered.dropLast(3)), "have"]
        }
        if lowered.hasSuffix("'ll"), lowered.count > 3 {
            return [String(lowered.dropLast(3)), "will"]
        }
        if lowered.hasSuffix("'d"), lowered.count > 2 {
            return [String(lowered.dropLast(2)), "would"]
        }
        if lowered.hasSuffix("'m"), lowered.count > 2 {
            return [String(lowered.dropLast(2)), "am"]
        }
        if lowered.hasSuffix("'s"), lowered.count > 2 {
            return [String(lowered.dropLast(2)), "is"]
        }
        return nil
    }

    private func spellOutNumericToken(_ token: String) -> [String]? {
        let cleaned = token.replacingOccurrences(of: ",", with: "")
        guard !cleaned.isEmpty else { return nil }

        if cleaned.contains(".") {
            let parts = cleaned.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
            if parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty,
               parts[0].allSatisfy({ $0.isNumber }), parts[1].allSatisfy({ $0.isNumber }) {
                var result = numericWordsFromInteger(parts[0]) ?? []
                if result.isEmpty {
                    return nil
                }
                result.append("point")
                for digit in parts[1] {
                    result.append(digitWord(digit))
                }
                return result
            }
            return nil
        }

        if cleaned.allSatisfy({ $0.isNumber }) {
            if let direct = numericWordsFromInteger(cleaned) {
                return direct
            }
            // Very large numbers: speak digit-by-digit.
            return cleaned.map(digitWord)
        }

        return nil
    }

    private func numericWordsFromInteger(_ digits: String) -> [String]? {
        guard let value = Int64(digits),
              let spelled = cardinalFormatter.string(from: NSNumber(value: value)) else {
            return nil
        }
        return splitTokenParts(spelled.lowercased())
    }

    private func digitWord(_ digit: Character) -> String {
        switch digit {
        case "0": return "zero"
        case "1": return "one"
        case "2": return "two"
        case "3": return "three"
        case "4": return "four"
        case "5": return "five"
        case "6": return "six"
        case "7": return "seven"
        case "8": return "eight"
        case "9": return "nine"
        default: return String(digit)
        }
    }

    private func splitTokenParts(_ token: String) -> [String] {
        var result: [String] = []
        var current = ""
        enum Kind { case letters, digits }
        var currentKind: Kind?

        for char in token {
            if char == "-" || char == "_" || char == "'" || char.isWhitespace {
                if !current.isEmpty {
                    result.append(current)
                    current = ""
                    currentKind = nil
                }
                continue
            }

            let nextKind: Kind
            if char.isNumber {
                nextKind = .digits
            } else if char.unicodeScalars.allSatisfy({ CharacterSet.letters.contains($0) }) {
                nextKind = .letters
            } else {
                // Treat unknown punctuation/symbols as hard separators.
                if !current.isEmpty {
                    result.append(current)
                    current = ""
                    currentKind = nil
                }
                continue
            }

            if let kind = currentKind, kind != nextKind, !current.isEmpty {
                result.append(current)
                current = ""
            }
            currentKind = nextKind
            current.append(char)
        }

        if !current.isEmpty {
            result.append(current)
        }
        return result
    }

    private func spellOutByCharacters(_ word: String, useUppercaseLetters: Bool) -> [String] {
        var chunks: [[String]] = []
        for char in word {
            if char == "'" || char == "-" || char == "_" {
                continue
            }
            if char.isNumber {
                let piece = resolveWordToPhonemes(digitWord(char), depth: 3)
                if !piece.isEmpty {
                    chunks.append(piece)
                }
                continue
            }

            let key = useUppercaseLetters ? String(char).uppercased() : String(char)
            if let fromLexicon = lookupLexiconPhonemes(key) {
                chunks.append(fromLexicon)
                continue
            }
            if let fromLower = lookupLexiconPhonemes(String(char).lowercased()) {
                chunks.append(fromLower)
                continue
            }
            if let charToken = vocabulary[String(char)] {
                let token = vocabulary.first(where: { $0.value == charToken })?.key ?? String(char)
                chunks.append([token])
            }
        }
        return mergePhonemeChunks(chunks)
    }

    private func loadVocabularyIfNeeded() throws {
        if !vocabulary.isEmpty {
            return
        }

        do {
            try loadFrontendAssetsIfNeeded()
        } catch {
            // Continue to legacy resources for backward compatibility.
        }
        if !vocabulary.isEmpty {
            return
        }

        guard let url = findVocabularyURL() else {
            let frontendHint = frontendAssetLoadError.map { " Frontend asset error: \($0)" } ?? ""
            throw KokoroTTSError.assetNotFound(
                "Kokoro vocabulary not found. Add `frontend_assets/manifest.json` and `frontend_bundle.us.json` under `kokoro_assets`, or add legacy `vocab_index.json` to app bundle/Documents.\(frontendHint)"
            )
        }

        let data = try Data(contentsOf: url)
        let jsonAny = try JSONSerialization.jsonObject(with: data)
        guard let root = jsonAny as? [String: Any], let vocabAny = root["vocab"] as? [String: Any] else {
            throw KokoroTTSError.unsupportedInput("Invalid vocab_index.json format at \(url.lastPathComponent)")
        }

        var parsed: [String: Int32] = [:]
        parsed.reserveCapacity(vocabAny.count)
        for (key, value) in vocabAny {
            if let number = value as? NSNumber {
                parsed[key] = number.int32Value
            } else if let intValue = value as? Int {
                parsed[key] = Int32(intValue)
            } else if let doubleValue = value as? Double {
                parsed[key] = Int32(doubleValue)
            }
        }

        guard !parsed.isEmpty else {
            throw KokoroTTSError.unsupportedInput("Vocabulary parsed as empty from \(url.lastPathComponent)")
        }
        vocabulary = parsed
    }

    private func loadPhonemeLexiconIfNeeded() {
        if phonemeLexiconLoadAttempted {
            return
        }
        phonemeLexiconLoadAttempted = true

        do {
            try loadFrontendAssetsIfNeeded()
        } catch {
            // Fall through to legacy lexicons.
        }
        if !caseSensitivePhonemeLexicon.isEmpty || !lowerPhonemeLexicon.isEmpty {
            return
        }

        if let goldURL = findLexiconURL(fileName: "us_gold.json") {
            try? loadLexiconEntries(at: goldURL, destination: &caseSensitivePhonemeLexicon)
        }

        if let silverURL = findLexiconURL(fileName: "us_silver.json") {
            try? loadLexiconEntries(at: silverURL, destination: &lowerPhonemeLexicon)
        }

        if let cacheURL = findLexiconURL(fileName: "us_lexicon_cache.json") {
            try? loadLexiconCache(at: cacheURL)
        }
    }

    private func loadFrontendAssetsIfNeeded() throws {
        if frontendAssetLoadAttempted {
            if let frontendAssetLoadError {
                throw KokoroTTSError.unsupportedInput(frontendAssetLoadError)
            }
            return
        }
        frontendAssetLoadAttempted = true

        do {
            guard let manifestURL = findFrontendManifestURL() else {
                throw KokoroTTSError.assetNotFound(
                    "Kokoro frontend manifest not found. Add `manifest.json` to `kokoro_assets/frontend_assets/`."
                )
            }
            AppDiag.info("Frontend", "loading manifest \(manifestURL.path)")

            let manifestData = try Data(contentsOf: manifestURL)
            let manifestAny = try JSONSerialization.jsonObject(with: manifestData)
            guard let manifest = manifestAny as? [String: Any] else {
                throw KokoroTTSError.unsupportedInput(
                    "Invalid frontend manifest format in \(manifestURL.lastPathComponent)"
                )
            }
            if let manifestFallbackPolicy = manifest["fallback_policy"] as? String,
               !manifestFallbackPolicy.isEmpty {
                frontendFallbackPolicy = manifestFallbackPolicy
            }

            guard let bundleFileName = manifest["bundle_json"] as? String, !bundleFileName.isEmpty else {
                throw KokoroTTSError.unsupportedInput(
                    "Frontend manifest missing `bundle_json` in \(manifestURL.lastPathComponent)"
                )
            }

            let siblingBundleURL = manifestURL.deletingLastPathComponent().appendingPathComponent(bundleFileName)
            let bundleURL: URL
            if FileManager.default.fileExists(atPath: siblingBundleURL.path) {
                bundleURL = siblingBundleURL
            } else if let discovered = findFrontendAssetURL(fileName: bundleFileName) {
                bundleURL = discovered
            } else {
                throw KokoroTTSError.assetNotFound(
                    "Frontend bundle `\(bundleFileName)` not found near \(manifestURL.lastPathComponent)."
                )
            }

            let bundleData = try Data(contentsOf: bundleURL)
            let bundleAny = try JSONSerialization.jsonObject(with: bundleData)
            guard let bundleRoot = bundleAny as? [String: Any] else {
                throw KokoroTTSError.unsupportedInput(
                    "Invalid frontend bundle format in \(bundleURL.lastPathComponent)"
                )
            }

            try applyFrontendBundle(bundleRoot)
            loadOptionalEspeakOOVFallbackLexicon(near: manifestURL.deletingLastPathComponent())
            frontendAssetLoadError = nil
            AppDiag.info("Frontend", "bundle loaded \(bundleURL.lastPathComponent) fallback_policy=\(frontendFallbackPolicy)")
        } catch {
            frontendAssetLoadError = error.localizedDescription
            AppDiag.error("Frontend", "asset load failed: \(error.localizedDescription)")
            throw error
        }
    }

    private func applyFrontendBundle(_ bundleRoot: [String: Any]) throws {
        if let bundleFallbackPolicy = bundleRoot["fallback_policy"] as? String,
           !bundleFallbackPolicy.isEmpty {
            frontendFallbackPolicy = bundleFallbackPolicy
        }
        guard let tokenMap = bundleRoot["token_map"] as? [String: Any] else {
            throw KokoroTTSError.unsupportedInput(
                "Frontend bundle missing `token_map`."
            )
        }

        var parsedVocabulary: [String: Int32] = [:]
        parsedVocabulary.reserveCapacity(tokenMap.count)
        for (token, value) in tokenMap {
            if let number = value as? NSNumber {
                parsedVocabulary[token] = number.int32Value
            } else if let intValue = value as? Int {
                parsedVocabulary[token] = Int32(intValue)
            } else if let doubleValue = value as? Double {
                parsedVocabulary[token] = Int32(doubleValue)
            }
        }
        guard !parsedVocabulary.isEmpty else {
            throw KokoroTTSError.unsupportedInput("Frontend token map parsed as empty.")
        }
        vocabulary = parsedVocabulary

        if let g2pRules = bundleRoot["g2p_rules"] as? [String: Any] {
            mergeSymbolWordMap(g2pRules["symbols"])
            mergeSymbolWordMap(g2pRules["add_symbols"])
        }

        frontendFallbackRules = []
        if let fallbackRules = bundleRoot["fallback_rules"] as? [String: Any],
           let replacements = fallbackRules["espeak_fallback_e2m"] as? [Any] {
            frontendFallbackRules = parseFallbackRules(replacements)
        }

        caseSensitivePhonemeLexicon.removeAll(keepingCapacity: true)
        lowerPhonemeLexicon.removeAll(keepingCapacity: true)
        if let lexicon = bundleRoot["lexicon"] as? [String: Any] {
            if let gold = lexicon["gold"] as? [String: Any] {
                loadLexiconEntries(fromDictionary: gold, destination: &caseSensitivePhonemeLexicon)
            }
            if let silver = lexicon["silver"] as? [String: Any] {
                loadLexiconEntries(fromDictionary: silver, destination: &lowerPhonemeLexicon)
            }
        }
    }

    private func mergeSymbolWordMap(_ value: Any?) {
        guard let dict = value as? [String: Any] else {
            return
        }
        for (symbol, wordValue) in dict {
            if let word = wordValue as? String, !word.isEmpty {
                symbolWordMap[symbol] = word.lowercased()
            }
        }
    }

    private func parseFallbackRules(_ entries: [Any]) -> [(from: String, to: String)] {
        var pairs: [(from: String, to: String)] = []
        pairs.reserveCapacity(entries.count)

        for entry in entries {
            guard let row = entry as? [Any], row.count >= 2 else {
                continue
            }
            guard let from = row[0] as? String, let to = row[1] as? String else {
                continue
            }
            pairs.append((from: from, to: to))
        }
        return pairs
    }

    private func resolveViaNativeEspeakFallback(_ loweredWord: String) -> [String]? {
        guard !loweredWord.isEmpty else { return nil }
        guard let bridge = loadNativeEspeakBridgeIfNeeded() else { return nil }
        guard let raw = bridge.phonemizeWord(loweredWord) else { return nil }

        let normalized = normalizeNativeEspeakOutput(raw)
        let tokens = splitIPAString(normalized, applyFallbackRules: false)
        guard !tokens.isEmpty else { return nil }

        storeEspeakFallbackCacheEntry(word: loweredWord, tokens: tokens)
        AppDiag.info("Fallback", "native espeak resolved '\(loweredWord)' tokens=\(tokens.count)")
        return tokens
    }

    private func storeEspeakFallbackCacheEntry(word: String, tokens: [String]) {
        guard !word.isEmpty, !tokens.isEmpty else { return }

        if let existingIndex = espeakOOVCacheInsertionOrder.firstIndex(of: word) {
            espeakOOVCacheInsertionOrder.remove(at: existingIndex)
        }

        espeakOOVFallbackLexicon[word] = tokens
        espeakOOVCacheInsertionOrder.append(word)

        while espeakOOVCacheInsertionOrder.count > maxEspeakOOVCacheEntries {
            let evictedWord = espeakOOVCacheInsertionOrder.removeFirst()
            espeakOOVFallbackLexicon.removeValue(forKey: evictedWord)
        }
    }

    private func normalizeNativeEspeakOutput(_ raw: String) -> String {
        var out = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "͡", with: "^")

        while out.contains("  ") {
            out = out.replacingOccurrences(of: "  ", with: " ")
        }
        while out.contains("__") {
            out = out.replacingOccurrences(of: "__", with: "_")
        }
        out = out.replacingOccurrences(of: "_ ", with: " ")

        for rule in frontendFallbackRules {
            out = out.replacingOccurrences(of: rule.from, with: rule.to)
        }

        out = rewriteSyllabicMarkers(out)
        out = out.replacingOccurrences(of: "\u{0329}", with: "")

        // US-English postprocessing to mirror Python fallback behavior.
        out = out.replacingOccurrences(of: "o^ʊ", with: "O")
        out = out.replacingOccurrences(of: "ɜːɹ", with: "ɜɹ")
        out = out.replacingOccurrences(of: "ɜː", with: "ɜɹ")
        out = out.replacingOccurrences(of: "ɪə", with: "iə")
        out = out.replacingOccurrences(of: "ː", with: "")
        out = out.replacingOccurrences(of: "o", with: "ɔ")
        out = out.replacingOccurrences(of: "^", with: "")
        return out
    }

    private func rewriteSyllabicMarkers(_ text: String) -> String {
        guard let schwaLike = UnicodeScalar(0x1D4A) else {
            return text
        }

        var out: [UnicodeScalar] = []
        out.reserveCapacity(text.unicodeScalars.count)

        for scalar in text.unicodeScalars {
            if scalar.value == 0x0329 {
                if let last = out.last,
                   !CharacterSet.whitespacesAndNewlines.contains(last) {
                    _ = out.popLast()
                    out.append(schwaLike)
                    out.append(last)
                }
                continue
            }
            out.append(scalar)
        }
        return String(String.UnicodeScalarView(out))
    }

    private func prewarmNativeEspeakIfNeeded() {
        guard isStrictEspeakParityMode else { return }
        _ = loadNativeEspeakBridgeIfNeeded()
        if nativeEspeakBridge == nil, let err = nativeEspeakBridgeError, !err.isEmpty {
            AppDiag.warn("NativeEspeak", "strict mode prewarm unavailable: \(err)")
        }
    }

    private func loadNativeEspeakBridgeIfNeeded() -> NativeEspeakBridge? {
        if let existing = nativeEspeakBridge {
            return existing
        }

        let now = Date()
        if now < nativeEspeakBridgeRetryAfter {
            return nil
        }
        nativeEspeakBridgeLoadAttempted = true

        let libraryPaths = candidateNativeEspeakLibraryPaths()
        if libraryPaths.isEmpty {
            nativeEspeakBridgeError = "No embedded espeak-ng library found in app bundle/framework paths."
            nativeEspeakBridgeRetryAfter = now.addingTimeInterval(2.0)
            AppDiag.warn("NativeEspeak", nativeEspeakBridgeError ?? "no library paths")
            return nil
        }

        let dataPaths = candidateNativeEspeakDataPaths()
        AppDiag.info(
            "NativeEspeak",
            "attempt load libraries=\(libraryPaths.count) data_paths=\(dataPaths.count)"
        )
        AppDiag.info("NativeEspeak", "library_paths=\(libraryPaths.joined(separator: " | "))")
        if !dataPaths.isEmpty {
            AppDiag.info("NativeEspeak", "data_paths=\(dataPaths.joined(separator: " | "))")
        }
        do {
            let bridge = try NativeEspeakBridge(
                candidateLibraryPaths: libraryPaths,
                candidateDataPaths: dataPaths,
                voice: "en-us"
            )
            nativeEspeakBridge = bridge
            nativeEspeakBridgeError = nil
            nativeEspeakBridgeRetryAfter = .distantPast
            AppDiag.info("NativeEspeak", "bridge loaded successfully")
            return bridge
        } catch {
            nativeEspeakBridgeError = error.localizedDescription
            nativeEspeakBridgeRetryAfter = now.addingTimeInterval(2.0)
            AppDiag.error("NativeEspeak", error.localizedDescription)
            return nil
        }
    }

    private func candidateNativeEspeakLibraryPaths() -> [String] {
        var candidates: [String] = []

        if let frameworksPath = Bundle.main.privateFrameworksPath {
            let frameworkCandidates = [
                "\(frameworksPath)/libespeak-ng.1.dylib",
                "\(frameworksPath)/libespeak-ng.dylib",
                "\(frameworksPath)/EspeakNg.framework/EspeakNg",
                "\(frameworksPath)/espeak-ng.framework/espeak-ng",
                "\(frameworksPath)/libespeak-ng.framework/libespeak-ng",
            ]
            for path in frameworkCandidates where FileManager.default.fileExists(atPath: path) {
                candidates.append(path)
            }
        }

        #if targetEnvironment(simulator)
        let bundledNames = [
            "libespeak-ng.ios-sim.bin",
            "libespeak-ng.1.dylib",
            "libespeak-ng.dylib",
            "libespeak-ng.1.52.0.dylib",
        ]
        #else
        let bundledNames = [
            "libespeak-ng.ios.bin",
            "libespeak-ng.1.dylib",
            "libespeak-ng.dylib",
            "libespeak-ng.1.52.0.dylib",
        ]
        #endif
        for name in bundledNames {
            if let direct = Bundle.main.url(
                forResource: name,
                withExtension: nil,
                subdirectory: "kokoro_assets/espeak_runtime"
            ) {
                candidates.append(direct.path)
                continue
            }
            if let url = findBundledResource(named: name) {
                candidates.append(url.path)
            }
        }

        var deduped: [String] = []
        var seen: Set<String> = []
        for path in candidates where seen.insert(path).inserted {
            deduped.append(path)
        }
        return deduped
    }

    private func candidateNativeEspeakDataPaths() -> [String] {
        var candidates: [String] = []

        if let extracted = ensureExtractedEspeakDataDirectory() {
            candidates.append(extracted.path)
        }

        let rootCandidates = [
            "espeak-ng-data",
            "kokoro_assets/espeak-ng-data",
            "kokoro_assets/espeak_runtime/espeak-ng-data",
            "kokoro_assets/frontend_assets/espeak-ng-data",
        ]
        if let resourceRoot = Bundle.main.resourceURL {
            for rel in rootCandidates {
                let url = resourceRoot.appendingPathComponent(rel, isDirectory: true)
                if FileManager.default.fileExists(atPath: url.path) {
                    candidates.append(url.path)
                }
            }
        }

        if let marker = findBundledResource(named: "phontab", pathContains: "espeak-ng-data") {
            candidates.append(marker.deletingLastPathComponent().path)
        }

        var deduped: [String] = []
        var seen: Set<String> = []
        for path in candidates where seen.insert(path).inserted {
            deduped.append(path)
        }
        return deduped
    }

    private func ensureExtractedEspeakDataDirectory() -> URL? {
        if let cached = extractedEspeakDataPath, !cached.isEmpty {
            let url = URL(fileURLWithPath: cached, isDirectory: true)
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("phontab").path) {
                return url
            }
        }

        guard let bundleURL = findEspeakDataBundleURL() else {
            return nil
        }

        do {
            let bundleData = try Data(contentsOf: bundleURL)
            let bundleHash = fnv1a64Hex(bundleData)
            let bundleAny = try JSONSerialization.jsonObject(with: bundleData)
            guard let bundleRoot = bundleAny as? [String: Any],
                  let files = bundleRoot["files"] as? [String: Any],
                  !files.isEmpty else {
                return nil
            }

            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            let runtimeRoot = appSupport.appendingPathComponent("Kokoro82M", isDirectory: true)
            let dataRoot = runtimeRoot.appendingPathComponent("espeak-ng-data", isDirectory: true)
            let stampURL = runtimeRoot.appendingPathComponent("espeak-ng-data.bundle.fnv1a")

            let existingStamp = try? String(contentsOf: stampURL, encoding: .utf8)
            let hasMarker = FileManager.default.fileExists(atPath: dataRoot.appendingPathComponent("phontab").path)
            if existingStamp == bundleHash, hasMarker {
                extractedEspeakDataPath = dataRoot.path
                return dataRoot
            }

            if FileManager.default.fileExists(atPath: dataRoot.path) {
                try FileManager.default.removeItem(at: dataRoot)
            }
            try FileManager.default.createDirectory(at: dataRoot, withIntermediateDirectories: true)

            for (relativePath, payloadAny) in files {
                guard let payload = payloadAny as? String,
                      let decoded = Data(base64Encoded: payload) else {
                    continue
                }
                if relativePath.contains("..") || relativePath.hasPrefix("/") {
                    continue
                }

                let destination = dataRoot.appendingPathComponent(relativePath)
                let destinationDir = destination.deletingLastPathComponent()
                try FileManager.default.createDirectory(at: destinationDir, withIntermediateDirectories: true)
                try decoded.write(to: destination)
            }

            try bundleHash.write(to: stampURL, atomically: true, encoding: .utf8)
            extractedEspeakDataPath = dataRoot.path
            return dataRoot
        } catch {
            nativeEspeakBridgeError = "Failed to extract espeak-ng-data bundle: \(error.localizedDescription)"
            return nil
        }
    }

    private func findEspeakDataBundleURL() -> URL? {
        if let direct = Bundle.main.url(
            forResource: "espeak-ng-data.bundle",
            withExtension: "json",
            subdirectory: "kokoro_assets/espeak_runtime"
        ) {
            return direct
        }
        if let bundled = findBundledResource(
            named: "espeak-ng-data.bundle.json",
            pathContains: "/kokoro_assets/espeak_runtime/"
        ) {
            return bundled
        }
        if let any = findBundledResource(named: "espeak-ng-data.bundle.json") {
            return any
        }
        if let docs = findDocumentsResource(
            named: "espeak-ng-data.bundle.json",
            pathContains: "/kokoro_assets/espeak_runtime/"
        ) {
            return docs
        }
        return findDocumentsResource(named: "espeak-ng-data.bundle.json")
    }

    private func fnv1a64Hex(_ data: Data) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        let prime: UInt64 = 0x100000001b3
        for byte in data {
            hash ^= UInt64(byte)
            hash = hash &* prime
        }
        return String(format: "%016llx", hash)
    }

    private func loadOptionalEspeakOOVFallbackLexicon(near frontendAssetsDirectory: URL) {
        espeakOOVFallbackLexicon.removeAll(keepingCapacity: true)
        espeakOOVCacheInsertionOrder.removeAll(keepingCapacity: true)

        let candidates = [
            "espeak_oov_cache.us.json",
            "espeak_oov_cache.json",
            "oov_espeak_cache.us.json",
            "oov_espeak_cache.json",
        ]

        for fileName in candidates {
            let sidecar = frontendAssetsDirectory.appendingPathComponent(fileName)
            if FileManager.default.fileExists(atPath: sidecar.path),
               let parsed = try? parseEspeakOOVFallbackLexicon(at: sidecar),
               !parsed.isEmpty {
                espeakOOVFallbackLexicon = parsed
                espeakOOVCacheInsertionOrder = Array(parsed.keys)
                return
            }

            if let discovered = findFrontendAssetURL(fileName: fileName),
               let parsed = try? parseEspeakOOVFallbackLexicon(at: discovered),
               !parsed.isEmpty {
                espeakOOVFallbackLexicon = parsed
                espeakOOVCacheInsertionOrder = Array(parsed.keys)
                return
            }
        }
    }

    private func parseEspeakOOVFallbackLexicon(at url: URL) throws -> [String: [String]] {
        let data = try Data(contentsOf: url)
        let jsonAny = try JSONSerialization.jsonObject(with: data)
        guard let root = jsonAny as? [String: Any] else {
            return [:]
        }

        let sourceMap: [String: Any]
        if let entries = root["entries"] as? [String: Any] {
            sourceMap = entries
        } else if let lexicon = root["lexicon"] as? [String: Any] {
            sourceMap = lexicon
        } else {
            sourceMap = root
        }

        var parsed: [String: [String]] = [:]
        parsed.reserveCapacity(sourceMap.count)
        for (word, value) in sourceMap {
            let key = word.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !key.isEmpty else { continue }
            if let sequence = parsePhonemeSequence(from: value), !sequence.isEmpty {
                parsed[key] = sequence
            }
        }
        return parsed
    }

    private func findFrontendManifestURL() -> URL? {
        if let direct = Bundle.main.url(
            forResource: "manifest",
            withExtension: "json",
            subdirectory: "kokoro_assets/frontend_assets"
        ) {
            return direct
        }
        if let directRoot = Bundle.main.url(forResource: "manifest", withExtension: "json") {
            return directRoot
        }
        if let bundled = findBundledResource(named: "manifest.json", pathContains: "/kokoro_assets/frontend_assets/") {
            return bundled
        }
        if let bundledAny = findBundledResource(named: "manifest.json") {
            return bundledAny
        }
        if let docs = findDocumentsResource(named: "manifest.json", pathContains: "/kokoro_assets/frontend_assets/") {
            return docs
        }
        if let docsAny = findDocumentsResource(named: "manifest.json") {
            return docsAny
        }
        return nil
    }

    private func findFrontendAssetURL(fileName: String) -> URL? {
        let nsName = fileName as NSString
        let stem = nsName.deletingPathExtension
        let ext = nsName.pathExtension
        if !stem.isEmpty, !ext.isEmpty, let directRoot = Bundle.main.url(forResource: stem, withExtension: ext) {
            return directRoot
        }
        if let bundled = findBundledResource(named: fileName, pathContains: "/kokoro_assets/frontend_assets/") {
            return bundled
        }
        if let bundledAny = findBundledResource(named: fileName) {
            return bundledAny
        }
        if let docs = findDocumentsResource(named: fileName, pathContains: "/kokoro_assets/frontend_assets/") {
            return docs
        }
        if let docsAny = findDocumentsResource(named: fileName) {
            return docsAny
        }
        return nil
    }

    private func findLexiconURL(fileName: String) -> URL? {
        if let bundled = findBundledResource(named: fileName) {
            return bundled
        }
        if let docs = findDocumentsResource(named: fileName) {
            return docs
        }
        return nil
    }

    private func loadLexiconEntries(at url: URL, destination: inout [String: [String]]) throws {
        let data = try Data(contentsOf: url)
        let json = try JSONSerialization.jsonObject(with: data)
        guard let dict = json as? [String: Any] else {
            return
        }

        loadLexiconEntries(fromDictionary: dict, destination: &destination)
    }

    private func loadLexiconEntries(
        fromDictionary dict: [String: Any],
        destination: inout [String: [String]]
    ) {
        var parsed: [String: [String]] = [:]
        parsed.reserveCapacity(dict.count)
        for (key, value) in dict {
            if let phonemes = parsePhonemeSequence(from: value), !phonemes.isEmpty {
                parsed[key] = phonemes
            }
        }
        if !parsed.isEmpty {
            destination.merge(parsed) { current, _ in current }
        }
    }

    private func loadLexiconCache(at url: URL) throws {
        let data = try Data(contentsOf: url)
        let json = try JSONSerialization.jsonObject(with: data)
        guard let root = json as? [String: Any] else {
            return
        }

        if let caseSensitive = root["caseSensitive"] as? [String: Any] {
            var parsed: [String: [String]] = [:]
            parsed.reserveCapacity(caseSensitive.count)
            for (word, value) in caseSensitive {
                if let sequence = parsePhonemeSequence(from: value), !sequence.isEmpty {
                    parsed[word] = sequence
                }
            }
            caseSensitivePhonemeLexicon.merge(parsed) { current, _ in current }
        }

        if let lower = root["lower"] as? [String: Any] {
            var parsed: [String: [String]] = [:]
            parsed.reserveCapacity(lower.count)
            for (word, value) in lower {
                if let sequence = parsePhonemeSequence(from: value), !sequence.isEmpty {
                    parsed[word] = sequence
                }
            }
            lowerPhonemeLexicon.merge(parsed) { current, _ in current }
        }
    }

    private func parsePhonemeSequence(from value: Any) -> [String]? {
        if let stringValue = value as? String {
            return splitIPAString(stringValue)
        }
        if let map = value as? [String: Any] {
            let priorityKeys = ["DEFAULT", "default", "None", "none", "0"]
            for key in priorityKeys {
                if let candidate = map[key], let parsed = parsePhonemeSequence(from: candidate), !parsed.isEmpty {
                    return parsed
                }
            }
            for candidate in map.values {
                if let parsed = parsePhonemeSequence(from: candidate), !parsed.isEmpty {
                    return parsed
                }
            }
            return nil
        }
        if let array = value as? [String] {
            let filtered = array.filter { vocabulary[$0] != nil || $0 == " " }
            return filtered.isEmpty ? nil : filtered
        }
        if let array = value as? [Any] {
            var tokens: [String] = []
            tokens.reserveCapacity(array.count)
            for item in array {
                if let token = item as? String {
                    if vocabulary[token] != nil || token == " " {
                        tokens.append(token)
                    }
                    continue
                }
                if let number = item as? NSNumber {
                    let token = String(number.intValue)
                    if vocabulary[token] != nil {
                        tokens.append(token)
                    }
                }
            }
            return tokens.isEmpty ? nil : tokens
        }
        return nil
    }

    private func splitIPAString(_ ipa: String, applyFallbackRules: Bool = true) -> [String] {
        var normalized = ipa
        if applyFallbackRules, !frontendFallbackRules.isEmpty {
            for rule in frontendFallbackRules {
                normalized = normalized.replacingOccurrences(of: rule.from, with: rule.to)
            }
        }

        var tokens: [String] = []
        tokens.reserveCapacity(normalized.count)
        for char in normalized {
            let token = String(char)
            if vocabulary[token] != nil || token == " " {
                tokens.append(token)
            }
        }
        return tokens
    }

    private func resolveVoiceEmbedding(
        voiceID: String,
        phonemeCount: Int,
        expectedDimension: Int
    ) throws -> [Float] {
        let payload: Any
        if let cached = voiceEmbeddingPayloads[voiceID] {
            payload = cached
        } else {
            guard let url = findVoiceEmbeddingURL(voiceID: voiceID) else {
                throw KokoroTTSError.assetNotFound(
                    "Kokoro voice embedding `\(voiceID).json` not found. Add it to app bundle (e.g. `kokoro_assets/voices/`) or app Documents."
                )
            }
            let data = try Data(contentsOf: url)
            payload = try JSONSerialization.jsonObject(with: data)
            voiceEmbeddingPayloads[voiceID] = payload
        }

        guard let vector = parseVoiceEmbeddingVector(
            payload,
            voiceID: voiceID,
            phonemeCount: phonemeCount
        ) else {
            throw KokoroTTSError.unsupportedInput("Could not parse voice embedding for \(voiceID)")
        }

        if !didLogVoiceEmbeddingMode {
            let mode = enforceSingleVoiceEmbedding ? "single_embedding" : "dynamic_embedding"
            AppDiag.info("Kokoro", "voice_embedding voice=\(voiceID) mode=\(mode)")
            didLogVoiceEmbeddingMode = true
        }

        if vector.count == expectedDimension {
            return vector
        }
        if vector.count > expectedDimension {
            return Array(vector.prefix(expectedDimension))
        }

        var padded = vector
        padded.append(contentsOf: Array(repeating: 0, count: expectedDimension - vector.count))
        return padded
    }

    private func parseVoiceEmbeddingVector(
        _ json: Any,
        voiceID: String,
        phonemeCount: Int
    ) -> [Float]? {
        if let direct = toFloatArray(json) {
            return direct
        }
        guard let dict = json as? [String: Any] else {
            return nil
        }

        if let embedding = dict["embedding"], let parsed = toFloatArray(embedding) {
            return parsed
        }
        if let voiceNamed = dict[voiceID], let parsed = toFloatArray(voiceNamed) {
            return parsed
        }
        if enforceSingleVoiceEmbedding {
            // Do not fall back to dynamic-length vectors or arbitrary dictionary values.
            // This prevents turn-to-turn timbre drift and makes voice behavior deterministic.
            return nil
        }
        if let exact = dict[String(phonemeCount)], let parsed = toFloatArray(exact) {
            return parsed
        }

        let numericKeys = dict.keys.compactMap(Int.init).sorted()
        if let fallbackKey = numericKeys.last(where: { $0 <= phonemeCount }),
           let value = dict[String(fallbackKey)],
           let parsed = toFloatArray(value) {
            return parsed
        }

        for value in dict.values {
            if let parsed = toFloatArray(value) {
                return parsed
            }
        }
        return nil
    }

    private func toFloatArray(_ value: Any) -> [Float]? {
        if let arr = value as? [Float] {
            return arr
        }
        if let arr = value as? [Double] {
            return arr.map(Float.init)
        }
        if let arr = value as? [NSNumber] {
            return arr.map(\.floatValue)
        }
        if let arr = value as? [Any] {
            var out: [Float] = []
            out.reserveCapacity(arr.count)
            for item in arr {
                if let number = item as? NSNumber {
                    out.append(number.floatValue)
                } else if let doubleValue = item as? Double {
                    out.append(Float(doubleValue))
                } else if let floatValue = item as? Float {
                    out.append(floatValue)
                } else {
                    return nil
                }
            }
            return out
        }
        return nil
    }

    private func findVocabularyURL() -> URL? {
        if let direct = Bundle.main.url(forResource: "vocab_index", withExtension: "json") {
            return direct
        }
        if let inAssets = Bundle.main.url(
            forResource: "vocab_index",
            withExtension: "json",
            subdirectory: "kokoro_assets"
        ) {
            return inAssets
        }
        if let inBundle = findBundledResource(named: "vocab_index.json") {
            return inBundle
        }
        if let inDocs = findDocumentsResource(named: "vocab_index.json") {
            return inDocs
        }
        return nil
    }

    private func findVoiceEmbeddingURL(voiceID: String) -> URL? {
        if let inVoices = Bundle.main.url(forResource: voiceID, withExtension: "json", subdirectory: "voices") {
            return inVoices
        }
        if let inAssetsVoices = Bundle.main.url(
            forResource: voiceID,
            withExtension: "json",
            subdirectory: "kokoro_assets/voices"
        ) {
            return inAssetsVoices
        }
        if let direct = Bundle.main.url(forResource: voiceID, withExtension: "json") {
            return direct
        }

        let fileName = "\(voiceID).json"
        if let inBundle = findBundledResource(named: fileName) {
            return inBundle
        }
        if let inDocs = findDocumentsResource(named: fileName) {
            return inDocs
        }
        return nil
    }

    private func findBundledResource(named fileName: String, pathContains: String? = nil) -> URL? {
        guard let root = Bundle.main.resourceURL else {
            return nil
        }
        return findResource(named: fileName, under: root, pathContains: pathContains)
    }

    private func findDocumentsResource(named fileName: String, pathContains: String? = nil) -> URL? {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }

        let candidates = [
            docs.appendingPathComponent(fileName),
            docs.appendingPathComponent("voices").appendingPathComponent(fileName),
            docs.appendingPathComponent("kokoro_assets").appendingPathComponent(fileName),
            docs.appendingPathComponent("kokoro_assets").appendingPathComponent("voices").appendingPathComponent(fileName),
            docs.appendingPathComponent("kokoro_assets").appendingPathComponent("frontend_assets").appendingPathComponent(fileName),
        ]
        for candidate in candidates where FileManager.default.fileExists(atPath: candidate.path) {
            if let pathContains, !candidate.path.contains(pathContains) {
                continue
            }
            return candidate
        }
        return findResource(named: fileName, under: docs, pathContains: pathContains)
    }

    private func findResource(named fileName: String, under root: URL, pathContains: String? = nil) -> URL? {
        guard let enumerator = FileManager.default.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }

        for case let url as URL in enumerator {
            if url.lastPathComponent == fileName {
                if let pathContains, !url.path.contains(pathContains) {
                    continue
                }
                return url
            }
        }
        return nil
    }

    private func extractSampleRate(from provider: MLFeatureProvider) -> Double? {
        for key in provider.featureNames {
            let lower = key.lowercased()
            guard lower.contains("sample") || lower.contains("rate") else { continue }
            guard let value = provider.featureValue(for: key) else { continue }
            switch value.type {
            case .int64:
                return Double(value.int64Value)
            case .double:
                return value.doubleValue
            default:
                continue
            }
        }
        return nil
    }

    private func flattenToFloatArray(_ array: MLMultiArray, maxCount: Int? = nil) -> [Float] {
        let count = min(array.count, max(0, maxCount ?? array.count))
        var output = [Float](repeating: 0, count: count)
        switch array.dataType {
        case .float32:
            let ptr = UnsafeMutablePointer<Float32>(OpaquePointer(array.dataPointer))
            for idx in 0..<count {
                output[idx] = ptr[idx]
            }
        case .float16:
            let ptr = UnsafeMutablePointer<UInt16>(OpaquePointer(array.dataPointer))
            for idx in 0..<count {
                output[idx] = Float(Float16(bitPattern: ptr[idx]))
            }
        case .double:
            let ptr = UnsafeMutablePointer<Double>(OpaquePointer(array.dataPointer))
            for idx in 0..<count {
                output[idx] = Float(ptr[idx])
            }
        case .int32:
            let ptr = UnsafeMutablePointer<Int32>(OpaquePointer(array.dataPointer))
            for idx in 0..<count {
                output[idx] = Float(ptr[idx])
            }
        default:
            break
        }
        return output
    }

    private func flattenToIntArray(_ array: MLMultiArray, maxCount: Int? = nil) -> [Int] {
        let count = min(array.count, max(0, maxCount ?? array.count))
        var output = [Int](repeating: 0, count: count)

        if array.dataType == .int32 {
            let ptr = UnsafeMutablePointer<Int32>(OpaquePointer(array.dataPointer))
            for idx in 0..<count {
                output[idx] = Int(ptr[idx])
            }
            return output
        }

        for idx in 0..<count {
            output[idx] = array[idx].intValue
        }
        return output
    }

    /// Pre-start the audio engine so the first buffer plays without engine-start delay.
    func prewarmAudioEngine() {
        if !audioEngine.isRunning {
            do {
                try audioEngine.start()
                AppDiag.info("Audio", "engine pre-warmed")
            } catch {
                AppDiag.warn("Audio", "engine pre-warm failed: \(error.localizedDescription)")
            }
        }
    }

    /// Create a minimal silent buffer used as a completion sentinel after streaming.
    private func makeSilenceBuffer() -> AVAudioPCMBuffer {
        let format = AVAudioFormat(standardFormatWithSampleRate: currentSampleRate, channels: 1)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1)!
        buffer.frameLength = 1
        buffer.floatChannelData![0][0] = 0
        return buffer
    }

    private func reconnectPlayer(sampleRate: Double) {
        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)
        audioEngine.disconnectNodeOutput(playerNode)
        audioEngine.connect(playerNode, to: audioEngine.mainMixerNode, format: format)
        currentSampleRate = sampleRate
    }

    private func play(samples: [Float], sampleRate: Double, volume: Float) throws {
        let sampleCount = samples.count
        let seconds = sampleRate > 0 ? Double(sampleCount) / sampleRate : 0
        AppDiag.info(
            "Audio",
            "schedule samples=\(sampleCount) sample_rate=\(Int(sampleRate)) seconds=\(String(format: "%.2f", seconds)) volume=\(String(format: "%.2f", volume))"
        )
        if playerNode.isPlaying {
            AppDiag.warn("Audio", "Interrupting active playback for new utterance")
        }
        if sampleRate != currentSampleRate {
            reconnectPlayer(sampleRate: sampleRate)
        }

        let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)
        let frameCount = AVAudioFrameCount(sampleCount)
        guard let format, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            throw KokoroTTSError.failedToCreateAudioBuffer
        }
        buffer.frameLength = frameCount

        if let channelData = buffer.floatChannelData?[0] {
            for idx in 0..<sampleCount {
                channelData[idx] = samples[idx]
            }
        } else {
            throw KokoroTTSError.failedToCreateAudioBuffer
        }

        if !audioEngine.isRunning {
            try audioEngine.start()
        }

        playerNode.stop()
        playerNode.volume = min(max(volume, 0.0), 1.0)
        playerNode.scheduleBuffer(buffer, at: nil, options: []) { [weak self] in
            Task { @MainActor in
                guard let self else { return }
                AppDiag.info(
                    "Audio",
                    "playback completed samples=\(sampleCount) seconds=\(String(format: "%.2f", seconds))"
                )
                if self.isPrepared {
                    self.status = "Ready"
                }
            }
        }
        playerNode.play()
    }
}
