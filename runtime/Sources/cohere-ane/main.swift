// Realtime captions for a host app, over standard input and output.
//
//   cohere-ane serve <modelDir>
//   cohere-ane file <modelDir> <manifest.jsonl>   (lines {"id","wav","lang"}; final JSON lines out)
//
// Input is frames of [op: 1 byte][length: UInt32 LE][payload]:
//   O  open a stream; payload "<id> <lang>" (lang "zh", "en", "ja"…; "" is zh)
//   A  audio: PCM16LE mono at 16 kHz
//   F  finish the stream: its final text follows
//   X  abandon the stream
// Output is JSON lines: {"ev":"ready"} once the models are loaded, then per stream
// {"ev":"partial","id":…,"text":…} (the whole text so far), {"ev":"piece",…,"start":…,"end":…}
// when a sentence is committed (text: the committed sentences so far; start/end: the
// sentence's audio, in seconds of the stream), and one {"ev":"final",…} or
// {"ev":"error",…,"msg":…}. Input sent before ready waits in memory.
//
// The open sentence is recognised again once a second of audio, verifying the
// previous refresh's tokens; it is committed at a pause or cut at 10 s.
import AVFoundation
import CoreML
import Foundation

let sr = 16000, frame = 320
let tick = 1.0, maxSeg = 10.0
let pauseCommit = 0.5, pauseMin = 0.3, lead = 0.3
let tokensPerSec = 8.0, tokenSlack = 12.0

func emit(_ o: [String: Any]) {
  var d = try! JSONSerialization.data(withJSONObject: o)
  d.append(0x0A)
  FileHandle.standardOutput.write(d)
}
func note(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }

let args = CommandLine.arguments
guard (args.count == 3 && args[1] == "serve") || (args.count == 4 && args[1] == "file") else {
  note("usage: cohere-ane serve <modelDir> | cohere-ane file <modelDir> <manifest.jsonl>")
  exit(2)
}
enum Cmd { case open(String, String), audio(Data), finish, abandon }
let cond = NSCondition()
var queue: [Cmd] = []
var inputEnded = false

func readFull(_ n: Int) -> Data? {
  var d = Data(count: n), got = 0
  while got < n {
    let r = d.withUnsafeMutableBytes { read(0, $0.baseAddress! + got, n - got) }
    if r <= 0 { return nil }
    got += r
  }
  return d
}

// Input is read and queued from the start, so a host need not wait for the models to load.
Thread.detachNewThread {
  while let h = readFull(5) {
    let op = h[0]
    let n = Int(h[1]) | Int(h[2]) << 8 | Int(h[3]) << 16 | Int(h[4]) << 24
    guard let p = n > 0 ? readFull(n) : Data() else { break }
    let c: Cmd?
    switch op {
    case UInt8(ascii: "O"):
      let f = String(decoding: p, as: UTF8.self).split(separator: " ", maxSplits: 1).map(String.init)
      c = .open(f.first ?? "", f.count > 1 ? f[1] : "")
    case UInt8(ascii: "A"): c = .audio(p)
    case UInt8(ascii: "F"): c = .finish
    case UInt8(ascii: "X"): c = .abandon
    default: c = nil
    }
    guard let c else { continue }
    cond.lock(); queue.append(c); cond.signal(); cond.unlock()
  }
  cond.lock(); inputEnded = true; cond.signal(); cond.unlock()
}

// The model directory's engine: Qwen3-ASR (embed.f16) or Cohere Transcribe 2.
let modelDir = URL(fileURLWithPath: args[2])
let engine: Engine = FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("embed.f16").path)
  ? try QwenEngine(dir: modelDir) : try CohereEngine(dir: modelDir)

// Load onto the Neural Engine before the first stream.
_ = try engine.transcribe([Float](repeating: 0, count: sr), lang: "zh", guess: [], budget: 8)
emit(engine.info.merging(["ev": "ready"]) { a, _ in a })

func isWide(_ c: Character) -> Bool {
  guard let u = c.unicodeScalars.first?.value else { return false }
  return (0x2E80...0x9FFF).contains(u) || (0xAC00...0xD7AF).contains(u) || (0xF900...0xFAFF).contains(u) || (0xFF00...0xFFEF).contains(u)
}
/// Joins sentences: no space next to CJK text or full-width punctuation.
func join(_ a: String, _ b: String) -> String {
  guard let l = a.last, let f = b.first else { return a + b }
  return isWide(l) || isWide(f) ? a + b : a + " " + b
}

final class Stream {
  let id: String, lang: String
  var pcm: [Float] = []
  var speech: [Bool] = [], rms: [Float] = []
  var segStart = 0.0, refreshed = 0.0
  var guess: [Int] = []
  var committed = ""
  var busy = 0.0, refreshes = 0
  var lat: [Double] = []
  // Speech gate that follows the recording's level: a frame is speech above 3x the
  // noise floor (rising 2x in 5 s), so a quiet recording is not taken for silence.
  var floor: Float = 1

  init(id: String, lang: String) {
    self.id = id
    self.lang = lang.isEmpty ? "zh" : lang
  }

  var seconds: Double { Double(pcm.count) / Double(sr) }

  func append(_ data: Data) {
    data.withUnsafeBytes { raw in
      for s in raw.bindMemory(to: Int16.self) { pcm.append(Float(Int16(littleEndian: s)) / 32768) }
    }
    flagFrames()
  }

  func append(samples: [Float]) {
    pcm += samples
    flagFrames()
  }

  func flagFrames() {
    while (speech.count + 1) * frame <= pcm.count {
      let o = speech.count * frame
      var s: Float = 0
      for j in 0..<frame { s += pcm[o + j] * pcm[o + j] }
      let r = (s / Float(frame)).squareRoot()
      floor = r < floor ? r : min(1, floor * 1.00278)
      rms.append(r)
      speech.append(r > max(3e-4, 3 * floor))
    }
  }

  func fr(_ sec: Double) -> Int { Int(sec * Double(sr)) / frame }
  func hasSpeech(_ from: Double, _ to: Double) -> Bool {
    let lo = max(0, fr(from)), hi = min(speech.count, fr(to))
    return lo < hi && speech[lo..<hi].contains(true)
  }
  func trailingSilence(_ from: Double, _ to: Double) -> Double {
    var i = min(speech.count, fr(to)) - 1, n = 0
    while i >= max(0, fr(from)) && !speech[i] { n += 1; i -= 1 }
    return Double(n * frame) / Double(sr)
  }
  /// The middle of the longest pause in [from, to), else its quietest frame.
  func findCut(_ from: Double, _ to: Double) -> Double {
    let lo = max(0, fr(from)), hi = min(speech.count, fr(to))
    guard lo < hi else { return to }
    var best = -1, bestLen = 0, run = 0
    for i in lo..<hi {
      if !speech[i] { run += 1; if run > bestLen { bestLen = run; best = i - run / 2 } } else { run = 0 }
    }
    if best >= 0 && Double(bestLen * frame) / Double(sr) >= pauseMin { return Double(best * frame) / Double(sr) }
    var q = lo
    for i in lo..<hi where rms[i] < rms[q] { q = i }
    return Double(q * frame) / Double(sr)
  }

  func decode(_ from: Double, _ to: Double, _ g: [Int]) throws -> [Int] {
    let to = min(to, from + engine.window - 0.02)
    let s = Array(pcm[Int(from * Double(sr))..<min(pcm.count, Int(to * Double(sr)))])
    let budget = Int(((to - from) * tokensPerSec + tokenSlack).rounded(.up))
    let t0 = Date()
    defer { busy += Date().timeIntervalSince(t0) }
    return try autoreleasepool {
      try engine.transcribe(s, lang: lang, guess: g, budget: budget)
    }
  }

  /// Adds the sentence heard over [from, to) to the committed text and says so with a
  /// piece: the committed text so far, which every later partial and the final begin with.
  func commit(_ t: String, _ from: Double, _ to: Double) {
    let t = t.trimmingCharacters(in: .whitespaces)
    guard !t.isEmpty else { return }
    committed = join(committed, t)
    emit(["ev": "piece", "id": id, "text": committed, "start": from, "end": to])
  }

  /// Commits the open sentence in pieces of at most maxSeg while it is longer,
  /// each cut at a pause in its second half.
  func cutLong(_ now: Double) throws {
    while now - segStart > maxSeg {
      let cut = findCut(segStart + maxSeg / 2, segStart + maxSeg)
      commit(engine.text(try decode(segStart, cut, guess)), segStart, cut)
      segStart = cut
      guess = []
    }
  }

  /// One refresh at the end of the audio so far.
  func refresh() throws {
    let now = seconds
    refreshed = now
    if !hasSpeech(segStart, now) { segStart = max(segStart, now - lead); guess = []; return }
    try cutLong(now)
    let t0 = Date()
    let toks = try decode(segStart, now, guess)
    refreshes += 1
    lat.append(Date().timeIntervalSince(t0))
    let t = engine.text(toks)
    let silence = trailingSilence(segStart, now)
    if silence >= pauseCommit {
      commit(t, segStart, now - silence)
      segStart = now - lead
      guess = []
      emit(["ev": "partial", "id": id, "text": committed])
    } else {
      guess = toks
      emit(["ev": "partial", "id": id, "text": join(committed, t)])
    }
  }

  func finish() throws {
    let now = seconds
    if hasSpeech(segStart, now) {
      try cutLong(now)
      commit(engine.text(try decode(segStart, now, guess)), segStart, now)
    }
    emit(["ev": "final", "id": id, "text": committed, "lang": lang])
    lat.sort()
    let p50 = lat.isEmpty ? 0 : lat[lat.count / 2], p90 = lat.isEmpty ? 0 : lat[lat.count * 9 / 10]
    note(String(format: "stream %@: audio=%.0fs refreshes=%d busy=%.1fs duty=%.1f%% p50=%.0fms p90=%.0fms",
                id, now, refreshes, busy, now > 0 ? busy / now * 100 : 0, p50 * 1000, p90 * 1000))
  }
}

if args[1] == "file" {
  // Offline: each recording whole, cut at pauses into pieces of at most maxSeg.
  for line in try String(contentsOfFile: args[3], encoding: .utf8).split(separator: "\n") {
    let m = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
    let f = try AVAudioFile(forReading: URL(fileURLWithPath: m["wav"] as! String), commonFormat: .pcmFormatFloat32, interleaved: false)
    let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
    try f.read(into: buf)
    let s = Stream(id: m["id"] as! String, lang: m["lang"] as? String ?? "")
    s.append(samples: Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength))))
    try s.finish()
  }
  exit(0)
}

var cur: Stream? = nil
func guarded(_ s: Stream, _ body: () throws -> Void) {
  do { try body() } catch {
    emit(["ev": "error", "id": s.id, "msg": "\(error)"])
    cur = nil
  }
}
while true {
  cond.lock()
  while queue.isEmpty && !inputEnded { cond.wait() }
  let cmds = queue, ended = inputEnded
  queue = []
  cond.unlock()
  for c in cmds {
    switch c {
    case .open(let id, let lang): cur = Stream(id: id, lang: lang)
    case .audio(let d): cur?.append(d)
    case .finish:
      if let s = cur { guarded(s) { try s.finish() }; cur = nil }
    case .abandon: cur = nil
    }
  }
  // A refresh that falls behind skips ahead to the latest audio.
  if let s = cur, s.seconds - s.refreshed >= tick { guarded(s) { try s.refresh() } }
  if ended && queue.isEmpty { exit(0) }
}
