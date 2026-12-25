// Prints the engine's results as key,value pairs for Validation/compare.py.
// Usage: oas-validate <data folder> [newton|bfgs] [accelerate|swift]
import Foundation
import OASCore
import OASValidation

let arguments = CommandLine.arguments
guard arguments.count >= 2 else {
    FileHandle.standardError.write(Data("usage: oas-validate <data folder> [newton|bfgs] [accelerate|swift]\n".utf8))
    exit(2)
}
for (key, value) in try validationReport(
    dataFolder: URL(fileURLWithPath: arguments[1]),
    method: arguments.contains("bfgs") ? .bfgs : .newtonRaphson,
    backend: arguments.contains("swift") ? PureSwiftBackend() : LinearAlgebra.defaultBackend
) {
    print("\(key),\(value)")
}
