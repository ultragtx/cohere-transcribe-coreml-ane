// Qwen3-ASR on the Neural Engine: log-mel on the host, an 8 s encoder window per call
// (attention stays within the window, as in the model), then the language model over
// the prompt and the audio embeddings, verifying the previous refresh's tokens 64 at a
// time with a host-kept KV cache, and a 1-token decoder from the first disagreement.
import Accelerate
import CoreML
import Foundation

final class QwenEngine: Engine {
  static let chunk = 100, winChunks = 8, tokPerChunk = 13
  static let winFrames = chunk * winChunks, winTokens = tokPerChunk * winChunks
  static let nFFT = 400, hop = 160, nFreq = 201, nMel = 128

  let enc: MLModel
  // The decoder for Q tokens and for one, each as parts of layers run in order
  // (hidden_out feeds the next part's hidden); no 1-token decoder: Q's decodes single tokens.
  let dq: [MLModel], d1: [MLModel]?
  let parts: [(Int, Int)]
  let L: Int, KV: Int, HD: Int, H: Int, C: Int, Q: Int, eos: Int
  let prefix: [Int], suffixHead: [Int], asrText: Int
  let langIDs: [String: [Int]]
  let embed: Data
  let vocab: [Int: [UInt8]]
  let melFilters: [Float]  // [nFreq][nMel]
  let dftCos: [Float], dftSin: [Float]  // [nFFT][nFreq]
  let hann: [Float]
  var cache: [MLMultiArray] = []
  let window = 12.0

  init(dir: URL) throws {
    let cfg = MLModelConfiguration()
    cfg.computeUnits = .cpuAndNeuralEngine
    let c = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("config.json"))) as! [String: Any]
    L = c["layers"] as! Int; KV = c["kv_heads"] as! Int; HD = c["head_dim"] as! Int; H = c["hidden"] as! Int
    C = c["cache"] as! Int; Q = c["q"] as! Int; eos = c["eos"] as! Int
    prefix = c["prefix"] as! [Int]; suffixHead = c["suffix_head"] as! [Int]; asrText = c["asr_text"] as! Int
    langIDs = c["lang"] as! [String: [Int]]
    func load(_ name: String) throws -> MLModel {
      try MLModel(contentsOf: dir.appendingPathComponent(name + ".mlmodelc"), configuration: cfg)
    }
    enc = try load("encoder_w8")
    let qn = Q, cn = C
    if let ps = c["parts"] as? [[Int]] {
      parts = ps.map { ($0[0], $0[1]) }
      dq = try (0..<ps.count).map { try load("decoder_q\(qn)_c\(cn)_p\($0)of\(ps.count)") }
      d1 = nil
    } else {
      parts = [(0, L)]
      dq = [try load("decoder_q\(Q)_c\(C)")]
      d1 = [try load("decoder_q1_c\(C)")]
    }
    embed = try Data(contentsOf: dir.appendingPathComponent("embed.f16"), options: .alwaysMapped)
    let vb = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("vocab_bytes.json"))) as! [String: String]
    var v: [Int: [UInt8]] = [:]
    for (k, hex) in vb {
      var b: [UInt8] = []
      var i = hex.startIndex
      while i < hex.endIndex {
        let j = hex.index(i, offsetBy: 2)
        b.append(UInt8(hex[i..<j], radix: 16)!)
        i = j
      }
      v[Int(k)!] = b
    }
    vocab = v
    let mf = try Data(contentsOf: dir.appendingPathComponent("mel_filters.f32"))
    melFilters = mf.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let N = Self.nFFT, F = Self.nFreq
    var cs = [Float](repeating: 0, count: N * F), sn = cs
    for n in 0..<N {
      for k in 0..<F {
        let a = 2 * Double.pi * Double(k * n % N) / Double(N)
        cs[n * F + k] = Float(cos(a)); sn[n * F + k] = Float(sin(a))
      }
    }
    dftCos = cs; dftSin = sn
    hann = (0..<N).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(N))) }
    for _ in 0..<(2 * L) {
      let a = try MLMultiArray(shape: [1, NSNumber(value: KV), NSNumber(value: C), NSNumber(value: HD)], dataType: .float16)
      memset(a.dataPointer, 0, a.count * 2)
      cache.append(a)
    }
  }

  var info: [String: Any] { ["model": "qwen3-asr", "layers": L, "cache": C, "decoderParts": parts.count] }

  /// Whisper-style log-mel, time-major [frames][128], as the model's feature extractor.
  func mel(_ audio: [Float]) -> ([Float], Int) {
    var x = audio
    if x.count < 8000 { x += [Float](repeating: 0, count: 8000 - x.count) }
    let N = Self.nFFT, F = Self.nFreq, M = Self.nMel, hop = Self.hop, pad = N / 2
    var p = [Float](repeating: 0, count: x.count + 2 * pad)
    for i in 0..<x.count { p[pad + i] = x[i] }
    for i in 0..<pad {
      p[pad - 1 - i] = x[min(x.count - 1, i + 1)]
      p[pad + x.count + i] = x[max(0, x.count - 2 - i)]
    }
    let T = x.count / hop
    var frames = [Float](repeating: 0, count: T * N)
    for t in 0..<T {
      for n in 0..<N { frames[t * N + n] = p[t * hop + n] * hann[n] }
    }
    var re = [Float](repeating: 0, count: T * F), im = re
    vDSP_mmul(frames, 1, dftCos, 1, &re, 1, vDSP_Length(T), vDSP_Length(F), vDSP_Length(N))
    vDSP_mmul(frames, 1, dftSin, 1, &im, 1, vDSP_Length(T), vDSP_Length(F), vDSP_Length(N))
    var power = [Float](repeating: 0, count: T * F)
    for i in 0..<(T * F) { power[i] = re[i] * re[i] + im[i] * im[i] }
    var mel = [Float](repeating: 0, count: T * M)
    vDSP_mmul(power, 1, melFilters, 1, &mel, 1, vDSP_Length(T), vDSP_Length(M), vDSP_Length(F))
    var top: Float = -.infinity
    for i in 0..<mel.count {
      mel[i] = log10(max(mel[i], 1e-10))
      top = max(top, mel[i])
    }
    for i in 0..<mel.count { mel[i] = (max(mel[i], top - 8) + 4) / 4 }
    return (mel, T)
  }

  static func postCNN(_ frames: Int) -> Int {
    var n = frames
    for _ in 0..<3 { n = n > 0 ? (n - 1) / 2 + 1 : 0 }
    return n
  }

  /// The audio embeddings, [tokens][H] fp16, window by window.
  func audio(_ samples: [Float]) throws -> [Float16] {
    let (mel, T) = mel(samples)
    var out: [Float16] = []
    let W = Self.winFrames
    for w in 0..<((T + W - 1) / W) {
      let f0 = w * W
      let m = try MLMultiArray(shape: [1, NSNumber(value: Self.nMel), NSNumber(value: W)], dataType: .float32)
      let mp = m.dataPointer.bindMemory(to: Float.self, capacity: m.count)
      mp.initialize(repeating: 0, count: m.count)
      for f in 0..<min(W, T - f0) {
        for b in 0..<Self.nMel { mp[b * W + f] = mel[(f0 + f) * Self.nMel + b] }
      }
      let mask = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: Self.winTokens)], dataType: .float16)
      let kp = mask.dataPointer.bindMemory(to: Float16.self, capacity: Self.winTokens)
      var valid: [Bool] = []
      for c in 0..<Self.winChunks {
        let fr = max(0, min(Self.chunk, T - f0 - c * Self.chunk))
        let n = Self.postCNN(fr)
        for t in 0..<Self.tokPerChunk { valid.append(t < n) }
      }
      for i in 0..<Self.winTokens { kp[i] = valid[i] ? 0 : kNeg }
      try autoreleasepool {
        let o = try enc.prediction(from: MLDictionaryFeatureProvider(dictionary: [
          "mel": MLFeatureValue(multiArray: m), "tok_mask": MLFeatureValue(multiArray: mask)]))
        let a = o.featureValue(for: "audio")!.multiArrayValue!
        let s = a.strides.map(\.intValue)
        let ap = a.dataPointer.bindMemory(to: Float16.self, capacity: a.count)
        for i in 0..<Self.winTokens where valid[i] {
          out.append(contentsOf: UnsafeBufferPointer(start: ap + i * s[1], count: H))
        }
      }
    }
    return out
  }

  enum Item { case token(Int), audio(Int) }

  func transcribe(_ samples: [Float], lang: String, guess: [Int], budget: Int) throws -> [Int] {
    let aud = try audio(samples)
    let A = aud.count / H
    let code = lang.split(separator: "-").first.map { $0.lowercased() } ?? "zh"
    var prompt: [Item] = prefix.map { .token($0) } + (0..<A).map { .audio($0) }
    prompt += (suffixHead + (langIDs[code] ?? langIDs["zh"]!) + [asrText]).map { .token($0) }
    return try decode(prompt: prompt, audio: aud, guess: guess, budget: budget)
  }

  func decode(prompt: [Item], audio aud: [Float16], guess: [Int], budget: Int) throws -> [Int] {
    var n = 0
    let P = prompt.count
    let budget = min(budget, C - P - 1)
    guard budget > 0 else { return [] }

    func run(_ items: [Item], _ chain: [MLModel], _ q: Int) throws -> [MLFeatureProvider] {
      let hid = try MLMultiArray(shape: [1, NSNumber(value: q), NSNumber(value: H)], dataType: .float16)
      let hp = hid.dataPointer.bindMemory(to: Float16.self, capacity: hid.count)
      memset(hid.dataPointer, 0, hid.count * 2)
      embed.withUnsafeBytes { raw in
        let ep = raw.bindMemory(to: Float16.self)
        for (r, it) in items.enumerated() {
          switch it {
          case .token(let id): (hp + r * H).update(from: ep.baseAddress! + id * H, count: H)
          case .audio(let i): aud.withUnsafeBufferPointer { (hp + r * H).update(from: $0.baseAddress! + i * H, count: H) }
          }
        }
      }
      let pos = try MLMultiArray(shape: [NSNumber(value: q)], dataType: .int32)
      let pp = pos.dataPointer.bindMemory(to: Int32.self, capacity: q)
      for r in 0..<q { pp[r] = Int32(min(n + r, C + q - 1)) }
      let W = C + q
      let m = try MLMultiArray(shape: [1, 1, NSNumber(value: q), NSNumber(value: W)], dataType: .float16)
      let mp = m.dataPointer.bindMemory(to: Float16.self, capacity: q * W)
      for r in 0..<q { for c in 0..<W { mp[r * W + c] = (c < n || (c >= C && c <= C + r)) ? 0 : kNeg } }
      var outs: [MLFeatureProvider] = []
      var h = MLFeatureValue(multiArray: hid)
      for (pi, model) in chain.enumerated() {
        var d: [String: MLFeatureValue] = ["hidden": h, "position_ids": MLFeatureValue(multiArray: pos),
                                           "self_mask": MLFeatureValue(multiArray: m)]
        for i in parts[pi].0..<parts[pi].1 {
          d["k_cache_\(i)"] = MLFeatureValue(multiArray: cache[2 * i]); d["v_cache_\(i)"] = MLFeatureValue(multiArray: cache[2 * i + 1])
        }
        let o = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: d))
        outs.append(o)
        if pi + 1 < chain.count { h = o.featureValue(for: "hidden_out")! }
      }
      return outs
    }
    func keep(_ outs: [MLFeatureProvider], _ count: Int) {
      for (pi, (a, b)) in parts.enumerated() { for i in a..<b {
        for (j, c) in ["k", "v"].enumerated() {
          let src = outs[pi].featureValue(for: "new_\(c)_\(i)")!.multiArrayValue!
          let dst = cache[2 * i + j]
          let ss = src.strides.map(\.intValue), ds = dst.strides.map(\.intValue)
          let sp = src.dataPointer.bindMemory(to: Float16.self, capacity: src.count)
          let dp = dst.dataPointer.bindMemory(to: Float16.self, capacity: dst.count)
          for h in 0..<KV { for t in 0..<count { memcpy(dp + h * ds[1] + (n + t) * ds[2], sp + h * ss[1] + t * ss[2], HD * 2) } }
        }
      } }
      n += count
    }
    func tokens(_ outs: [MLFeatureProvider], _ q: Int) -> [Int] {
      let a = outs.last!.featureValue(for: "token")!.multiArrayValue!
      let p = a.dataPointer.bindMemory(to: Int32.self, capacity: q), s = a.strides.last!.intValue
      return (0..<q).map { Int(p[$0 * s]) }
    }
    func tokenAt(_ it: Item) -> Int? { if case .token(let t) = it { return t } else { return nil } }

    let seq = prompt + guess.prefix(budget).map { Item.token($0) }
    var pos = 0, next = eos
    var out: [Int] = []
    while pos < seq.count {
      let chunk = Array(seq[pos..<min(seq.count, pos + Q)])
      let (pred, ok) = try autoreleasepool { () throws -> ([Int], Int) in
        let o = try run(chunk, dq, Q)
        let pred = tokens(o, Q)
        var ok = chunk.count
        for r in 0..<chunk.count {
          let idx = pos + r
          if idx + 1 < seq.count && idx + 1 >= P && pred[r] != tokenAt(seq[idx + 1]) { ok = r + 1; break }
        }
        keep(o, ok)
        return (pred, ok)
      }
      next = pred[ok - 1]
      if ok < chunk.count || pos + ok == seq.count {
        out = seq[P..<(pos + ok)].compactMap(tokenAt)
        break
      }
      pos += ok
    }
    while next != eos && out.count < budget && n < C {
      // Prompt lookup: where the guess goes on from the last token, its next tokens are a draft.
      var draft: [Int] = []
      if let j = guess.indices.first(where: { guess[$0] == next && ($0 == 0 ? out.isEmpty : (out.last == guess[$0 - 1])) }) {
        let room = min(15, budget - out.count - 1, C - n - 1)
        if room > 0 { draft = Array(guess[(j + 1)..<min(guess.count, j + 1 + room)]) }
      }
      if draft.isEmpty {
        out.append(next)
        next = try autoreleasepool { () throws -> Int in
          let o = d1 != nil ? try run([.token(next)], d1!, 1) : try run([.token(next)], dq, Q)
          keep(o, 1)
          return tokens(o, d1 != nil ? 1 : Q)[0]
        }
      } else {
        let input = [next] + draft
        let (m, nx) = try autoreleasepool { () throws -> (Int, Int) in
          let o = try run(input.map { .token($0) }, dq, Q)
          let pred = tokens(o, Q)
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
    var b: [UInt8] = []
    for id in ids { if let p = vocab[id] { b += p } }
    return String(decoding: b, as: UTF8.self).trimmingCharacters(in: .whitespaces)
  }
}
