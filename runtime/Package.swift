// swift-tools-version:5.10
import PackageDescription

let package = Package(
  name: "cohere-ane", platforms: [.macOS(.v14)],
  dependencies: [
    // Only for CohereMelSpectrogram, the model's log-mel front end.
    .package(url: "https://github.com/FluidInference/FluidAudio.git", revision: "21da845be254c736aa7f02e68e0b5e129f8deb6f")
  ],
  targets: [
    .executableTarget(name: "cohere-ane", dependencies: [.product(name: "FluidAudio", package: "FluidAudio")])
  ])
