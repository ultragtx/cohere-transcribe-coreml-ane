// Cohere Transcribe 2 on the Neural Engine: an encoder (or its parts) that emits
// the cross-attention K/V, a 16-token decoder that verifies guesses, a 1-token one.
import CoreML
import FluidAudio
import Foundation

let kFrames = 1200, kEncFrames = 150, kCache = 128, kQ = 16, kKVHeads = 4, kCrossHeads = 8, kHeadDim = 128
let kEOS = 3
let kNeg = Float16(-1e4)

final class LiveDecoder {
  // Per window size, the encoder or its parts in order (hidden_out feeds the next part's hidden).
  let encs: [(frames: Int, chain: [MLModel])]
  let kLayers: Int
  let dq: MLModel, d1: MLModel
  let mel = CohereMelSpectrogram()
  let vocab: [Int: String]
  var stats = (melMs: 0.0, encMs: 0.0, decMs: 0.0, qCalls: 0, q1Calls: 0)
  var lookup = ProcessInfo.processInfo.environment["NO_LOOKUP"] == nil

  /// Loads the models in `dir`: `encoder_<T>` windows, or a split encoder
  /// `encoder_1200_p<i>of<N>` run in order, and the two decoders.
  init(dir: URL) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let names = try FileManager.default.contentsOfDirectory(atPath: dir.path)
    func load(_ name: String) throws -> MLModel {
      try MLModel(contentsOf: dir.appendingPathComponent(name + ".mlmodelc"), configuration: cfg)
    }
    if let split = names.first(where: { $0.hasPrefix("encoder_1200_p0of") }) {
      let parts = Int(split.dropFirst("encoder_1200_p0of".count).prefix { $0.isNumber })!
      encs = [(1200, try (0..<parts).map { try load("encoder_1200_p\($0)of\(parts)") })]
    } else {
      encs = try [400, 800, 1200].filter { names.contains("encoder_\($0).mlmodelc") }.map { ($0, [try load("encoder_\($0)")]) }
    }
    dq = try load("decoder_q16_c128_f150")
    d1 = try load("decoder_q1_c128_f150")
    kLayers = dq.modelDescription.inputDescriptionsByName.keys.filter { $0.hasPrefix("k_cache_") }.count
    let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("vocab.json"))) as! [String: String]
    vocab = Dictionary(uniqueKeysWithValues: raw.map { (Int($0.key)!, $0.value) })
  }

  /// Time-major mel [1, T, 128] for the shortest encoder that holds it, and its valid frame count.
  func features(_ audio: [Float]) throws -> (MLMultiArray, Int, Int) {
    let out = mel.compute(audio: audio)
    let n0 = min(out.validFrames, out.mel.first?.count ?? 0)
    let pick = encs.firstIndex { $0.frames >= n0 } ?? (encs.count - 1)
    let T = encs[pick].frames
    let a = try MLMultiArray(shape: [1, NSNumber(value: T), 128], dataType: .float32)
    let p = a.dataPointer.bindMemory(to: Float.self, capacity: T * 128)
    p.initialize(repeating: 0, count: T * 128)
    let n = min(T, n0)
    for b in 0..<128 { let row = out.mel[b]; for t in 0..<n { p[t * 128 + b] = row[t] } }
    return (a, n, pick)
  }

  static func encFrames(_ n: Int) -> Int { var x = n; for _ in 0..<3 { x = (x - 1) / 2 + 1 }; return x }

  func encode(_ audio: [Float]) throws -> ([MLMultiArray], Int) {
    let t = Date()
    let (feat, n, pick) = try features(audio)
    stats.melMs += Date().timeIntervalSince(t) * 1000
    return try encode(features: feat, frames: n, pick: pick)
  }

  /// Runs the chosen encoder (or its parts) on time-major mel features.
  func encode(features feat: MLMultiArray, frames n: Int, pick: Int) throws -> ([MLMultiArray], Int) {
    let t = Date()
    let len = try MLMultiArray(shape: [1], dataType: .int32)
    len[0] = NSNumber(value: n)
    let lenV = MLFeatureValue(multiArray: len)
    var o = try encs[pick].chain[0].prediction(from: MLDictionaryFeatureProvider(dictionary: [
      "input_features": MLFeatureValue(multiArray: feat), "feature_length": lenV]))
    for part in encs[pick].chain.dropFirst() {
      let h = o.featureValue(for: "hidden_out")!
      o = try part.prediction(from: MLDictionaryFeatureProvider(dictionary: ["hidden": h, "feature_length": lenV]))
    }
    var cross: [MLMultiArray] = []
    for i in 0..<kLayers {
      for c in ["k", "v"] {
        let src = o.featureValue(for: "cross_\(c)_\(i)")!.multiArrayValue!
        let F = src.shape[2].intValue
        if F == kEncFrames { cross.append(src); continue }
        // Pad a shorter encoder's K/V to the decoder's kEncFrames; the cross mask hides the rest.
        let dst = try MLMultiArray(shape: [1, NSNumber(value: kCrossHeads), NSNumber(value: kEncFrames), NSNumber(value: kHeadDim)], dataType: .float16)
        memset(dst.dataPointer, 0, dst.count * 2)
        let ss = src.strides.map(\.intValue), ds = dst.strides.map(\.intValue)
        let sp = src.dataPointer.bindMemory(to: Float16.self, capacity: src.count)
        let dp = dst.dataPointer.bindMemory(to: Float16.self, capacity: dst.count)
        for h in 0..<kCrossHeads { for f in 0..<F { memcpy(dp + h * ds[1] + f * ds[2], sp + h * ss[1] + f * ss[2], kHeadDim * 2) } }
        cross.append(dst)
      }
    }
    stats.encMs += Date().timeIntervalSince(t) * 1000
    return (cross, Self.encFrames(n))
  }

  /// Greedy tokens after `prompt`, verifying `guess` kQ tokens per call.
  struct InvalidToken: Error {}

  func decode(cross: [MLMultiArray], valid: Int, prompt: [Int], guess: [Int], budget: Int) throws -> [Int] {
    let t0 = Date()
    defer { stats.decMs += Date().timeIntervalSince(t0) * 1000 }
    var cache: [MLMultiArray] = []
    for _ in 0..<(2 * kLayers) {
      let a = try MLMultiArray(shape: [1, NSNumber(value: kKVHeads), NSNumber(value: kCache), NSNumber(value: kHeadDim)], dataType: .float16)
      memset(a.dataPointer, 0, a.count * 2)
      cache.append(a)
    }
    let cmask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: kEncFrames)], dataType: .float16)
    let cm = cmask.dataPointer.bindMemory(to: Float16.self, capacity: kEncFrames)
    for f in 0..<kEncFrames { cm[f] = f < valid ? 0 : kNeg }
    var n = 0
    let budget = min(budget, kCache - prompt.count - 1)

    func run(_ ids: [Int], _ Q: Int) throws -> MLFeatureProvider {
      let idA = try MLMultiArray(shape: [1, NSNumber(value: Q)], dataType: .int32)
      let posA = try MLMultiArray(shape: [1, NSNumber(value: Q)], dataType: .int32)
      let ip = idA.dataPointer.bindMemory(to: Int32.self, capacity: Q), pp = posA.dataPointer.bindMemory(to: Int32.self, capacity: Q)
      for r in 0..<Q { ip[r] = Int32(r < ids.count ? ids[r] : 0); pp[r] = Int32(n + r) }
      let W = kCache + Q
      let m = try MLMultiArray(shape: [1, 1, NSNumber(value: Q), NSNumber(value: W)], dataType: .float16)
      let mp = m.dataPointer.bindMemory(to: Float16.self, capacity: Q * W)
      for r in 0..<Q { for c in 0..<W { mp[r * W + c] = (c < n || (c >= kCache && c <= kCache + r)) ? 0 : kNeg } }
      var d: [String: MLFeatureValue] = [
        "input_ids": MLFeatureValue(multiArray: idA), "position_ids": MLFeatureValue(multiArray: posA),
        "self_mask": MLFeatureValue(multiArray: m), "cross_mask": MLFeatureValue(multiArray: cmask)]
      for i in 0..<kLayers {
        d["cross_k_\(i)"] = MLFeatureValue(multiArray: cross[2 * i]); d["cross_v_\(i)"] = MLFeatureValue(multiArray: cross[2 * i + 1])
        d["k_cache_\(i)"] = MLFeatureValue(multiArray: cache[2 * i]); d["v_cache_\(i)"] = MLFeatureValue(multiArray: cache[2 * i + 1])
      }
      if Q == 1 { stats.q1Calls += 1 } else { stats.qCalls += 1 }
      return try (Q == 1 ? d1 : dq).prediction(from: MLDictionaryFeatureProvider(dictionary: d))
    }
    // Copies the first `count` positions' new K/V into the cache at n.
    func keep(_ o: MLFeatureProvider, _ count: Int) {
      for i in 0..<kLayers {
        for (j, c) in ["k", "v"].enumerated() {
          let src = o.featureValue(for: "new_\(c)_\(i)")!.multiArrayValue!
          let dst = cache[2 * i + j]
          let ss = src.strides.map(\.intValue), ds = dst.strides.map(\.intValue)
          let sp = src.dataPointer.bindMemory(to: Float16.self, capacity: src.count)
          let dp = dst.dataPointer.bindMemory(to: Float16.self, capacity: dst.count)
          for h in 0..<kKVHeads { for q in 0..<count {
            memcpy(dp + h * ds[1] + (n + q) * ds[2], sp + h * ss[1] + q * ss[2], kHeadDim * 2)
          } }
        }
      }
      n += count
    }
    func tokens(_ o: MLFeatureProvider, _ Q: Int) -> [Int] {
      let a = o.featureValue(for: "token")!.multiArrayValue!
      let p = a.dataPointer.bindMemory(to: Int32.self, capacity: Q), s = a.strides.last!.intValue
      return (0..<Q).map { Int(p[$0 * s]) }.map { (0..<16384).contains($0) ? $0 : -1 }
    }

    let seq = prompt + Array(guess.prefix(max(0, budget)))
    var pos = 0, next = kEOS
    var out: [Int] = []
    while pos < seq.count {
      let chunk = Array(seq[pos..<min(seq.count, pos + kQ)])
      // Core ML's outputs are autoreleased: drain them per call (FluidAudio #1245).
      let (pred, ok) = try autoreleasepool { () throws -> ([Int], Int) in
        let o = try run(chunk, kQ)
        let pred = tokens(o, kQ)
        if pred.prefix(chunk.count).contains(-1) { throw InvalidToken() }
        var ok = chunk.count
        for r in 0..<chunk.count {
          let idx = pos + r
          if idx + 1 < seq.count && idx + 1 >= prompt.count && pred[r] != seq[idx + 1] { ok = r + 1; break }
        }
        keep(o, ok)
        return (pred, ok)
      }
      next = pred[ok - 1]
      if ok < chunk.count || pos + ok == seq.count { out = Array(seq[prompt.count..<(pos + ok)]); break }
      pos += ok
    }
    while next != kEOS && out.count < budget && n < kCache {
      // Prompt lookup: where the guess goes on from the last two tokens, its
      // following tokens are a draft, verified in one call.
      var draft: [Int] = []
      if lookup {
        var best = -1
        for j in 0..<guess.count where guess[j] == next && (out.isEmpty || (j > 0 && guess[j - 1] == out.last!)) {
          if best < 0 || abs(j - out.count) < abs(best - out.count) { best = j }
        }
        if best >= 0 {
          let room = min(kQ - 1, budget - out.count - 1, kCache - n - 1)
          if room > 0 { draft = Array(guess[(best + 1)..<min(guess.count, best + 1 + room)]) }
        }
      }
      if draft.isEmpty {
        out.append(next)
        next = try autoreleasepool { () throws -> Int in
          let o = try run([next], 1)
          keep(o, 1)
          let t = tokens(o, 1)[0]
          if t < 0 { throw InvalidToken() }
          return t
        }
      } else {
        let input = [next] + draft
        let (m, nx) = try autoreleasepool { () throws -> (Int, Int) in
          let o = try run(input, kQ)
          let pred = tokens(o, kQ)
          var m = 0
          while m < draft.count && pred[m] == draft[m] { m += 1 }
          keep(o, 1 + m)
          return (m, pred[m])
        }
        out.append(next)
        out += draft[0..<m]
        next = nx
      }
    }
    return Array(out.prefix(budget))
  }

  func text(_ ids: [Int]) -> String {
    var bytes: [UInt8] = []
    for id in ids {
      guard let p = vocab[id], !(p.hasPrefix("<|") && p.hasSuffix("|>")) else { continue }
      if p.hasPrefix("<0x"), p.count == 6, let b = UInt8(p.dropFirst(3).prefix(2), radix: 16) { bytes.append(b); continue }
      bytes += Array(p.replacingOccurrences(of: "\u{2581}", with: " ").utf8)
    }
    return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespaces)
  }
}

/// A speech model the live loop recognises with: one stretch of audio, at most `window`
/// seconds, to greedy tokens, verifying `guess` (the previous refresh's tokens).
protocol Engine: AnyObject {
  var window: Double { get }
  var info: [String: Any] { get }
  func transcribe(_ audio: [Float], lang: String, guess: [Int], budget: Int) throws -> [Int]
  func text(_ ids: [Int]) -> String
}

/// Cohere Transcribe 2: the encoder's cross K/V, then the decoders.
final class CohereEngine: Engine {
  let dec: LiveDecoder
  let pieceID: [String: Int]
  init(dir: URL) throws {
    dec = try LiveDecoder(dir: dir)
    pieceID = Dictionary(dec.vocab.map { ($0.value, $0.key) }, uniquingKeysWith: { a, _ in a })
  }
  var window: Double { Double(kFrames) / 100 }
  var info: [String: Any] { ["model": "cohere", "layers": dec.kLayers, "encoderParts": dec.encs.last!.chain.count] }

  /// ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|lang|>
  func prompt(_ lang: String) -> [Int] {
    let code = lang.split(separator: "-").first.map { $0.lowercased() } ?? ""
    return [13764, 7, 4, 5, 221, pieceID["<|\(code)|>"] ?? 50]
  }

  func transcribe(_ audio: [Float], lang: String, guess: [Int], budget: Int) throws -> [Int] {
    let (cross, valid) = try dec.encode(audio)
    return try dec.decode(cross: cross, valid: valid, prompt: prompt(lang), guess: guess, budget: budget)
  }

  func text(_ ids: [Int]) -> String { dec.text(ids) }
}
