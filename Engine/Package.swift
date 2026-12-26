// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "OpenAnalysisEngine",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "OASCore", targets: ["OASCore"]),
        .library(name: "OASData", targets: ["OASData"]),
        .library(name: "OASModels", targets: ["OASModels"]),
        .executable(name: "oas-validate", targets: ["oas-validate"]),
    ],
    targets: [
        // The only target that touches Accelerate. A C shim lets us select Apple's
        // current LAPACK interface without unsafe compiler flags.
        .target(
            name: "CAccelerateShim",
            cSettings: [.define("ACCELERATE_NEW_LAPACK")],
            linkerSettings: [.linkedFramework("Accelerate", .when(platforms: [.macOS, .iOS]))]
        ),
        .target(name: "OASCore", dependencies: ["CAccelerateShim"]),
        .target(name: "OASData"),
        .target(name: "OASModels", dependencies: ["OASCore", "OASData"]),
        // The quantities compared with R and Python, shared by the tests and oas-validate.
        .target(name: "OASValidation", dependencies: ["OASCore", "OASData", "OASModels"]),
        .executableTarget(name: "oas-validate", dependencies: ["OASCore", "OASValidation"]),
        // Simulation studies, and single fits for comparison with other programs' packages.
        .executableTarget(name: "oas-study", dependencies: ["OASCore", "OASData", "OASModels"]),
        .testTarget(name: "OASCoreTests", dependencies: ["OASCore"]),
        .testTarget(name: "OASDataTests", dependencies: ["OASData"]),
        .testTarget(name: "OASModelsTests", dependencies: ["OASModels", "OASValidation"]),
    ]
)
