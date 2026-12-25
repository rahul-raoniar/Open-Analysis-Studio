import Foundation
import OASCore
import OASValidation
import Testing

let dataFolder = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().appending(path: "Validation/data")

/// Compares the engine with the results that R and Python last produced, so that any
/// change that moves a number fails here. Validation/run.sh reruns R and Python.
@Suite struct ReferenceTests {
    @Test(arguments: [Optimizer.Method.newtonRaphson, .bfgs], [true, false])
    func engineMatches(method: Optimizer.Method, usesAccelerate: Bool) throws {
        let backend: any LinearAlgebraBackend = usesAccelerate ? LinearAlgebra.defaultBackend : PureSwiftBackend()
        let results = try validationReport(dataFolder: dataFolder, method: method, backend: backend)
        for reference in ["r.csv", "python.csv"] {
            let file = dataFolder.appending(path: "../reference/\(reference)")
            var expected: [String: Double] = [:]
            for line in try String(contentsOf: file, encoding: .utf8).split(separator: "\n") {
                let comma = try #require(line.lastIndex(of: ","))
                expected[String(line[..<comma])] = Double(line[line.index(after: comma)...])
            }
            #expect(Set(results.map(\.key)) == Set(expected.keys))
            for (key, value) in results {
                let target = try #require(expected[key])
                // The same rule as Validation/compare.py.
                let size = max(abs(value), abs(target)), difference = abs(value - target)
                let error = size == 0 ? 0 : size > 1 || size < 1e-3 ? difference / size : difference
                #expect(error <= 1e-6, "\(key): \(value) but \(reference) has \(target)")
            }
        }
    }
}
