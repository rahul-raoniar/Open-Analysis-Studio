// Prints the engine's results as key,value pairs for Validation/compare.py.
// Usage: oas-validate <data folder> [newton|bfgs] [accelerate|swift] [interactions|slopes|random|correlated|multinomial|groups|placed|probit|inflated|inflated-slopes|inflated-parameters|cmp|cmp-slopes|cmp-parameters|lindley|frailty|linear-parameters|plots|tests|series|series-models|dynamic-models|volatility|systems|structural|regimes|interrupted|before-after|count-studies|distributions]
import Foundation
import OASCore
import OASValidation

let arguments = CommandLine.arguments
guard arguments.count >= 2 else {
    FileHandle.standardError.write(Data("usage: oas-validate <data folder> [newton|bfgs] [accelerate|swift] [interactions|slopes|random|correlated|multinomial|groups|placed|probit|inflated|inflated-slopes|inflated-parameters|cmp|cmp-slopes|cmp-parameters|lindley|frailty|linear-parameters|plots|tests|series|series-models|dynamic-models|volatility|systems|structural|regimes|interrupted|before-after|count-studies|distributions]\n".utf8))
    exit(2)
}
for (key, value) in try validationReport(
    arguments.contains("distributions") ? .distributions : arguments.contains("tests") ? .tests : arguments.contains("series") ? .series : arguments.contains("series-models") ? .seriesModels : arguments.contains("dynamic-models") ? .dynamicModels : arguments.contains("volatility") ? .volatility : arguments.contains("systems") ? .systems : arguments.contains("structural") ? .structural : arguments.contains("regimes") ? .regimes : arguments.contains("interrupted") ? .interrupted : arguments.contains("before-after") ? .beforeAfter : arguments.contains("count-studies") ? .countStudies : arguments.contains("plots") ? .plots : arguments.contains("slopes") ? .randomSlopes : arguments.contains("random") ? .randomParameters
        : arguments.contains("interactions") ? .interactions
        : arguments.contains("correlated") ? .correlatedParameters
        : arguments.contains("groups") ? .multinomialGroups
        : arguments.contains("placed") ? .placedDraws
        : arguments.contains("inflated") ? .zeroInflatedGroups
        : arguments.contains("inflated-slopes") ? .zeroInflatedSlopes
        : arguments.contains("inflated-parameters") ? .zeroInflatedParameters
        : arguments.contains("cmp") ? .cmpGroups
        : arguments.contains("cmp-slopes") ? .cmpSlopes
        : arguments.contains("cmp-parameters") ? .cmpParameters
        : arguments.contains("lindley") ? .lindley
        : arguments.contains("frailty") ? .frailty
        : arguments.contains("linear-parameters") ? .linearParameters
        : arguments.contains("probit") ? .multinomialProbit
        : arguments.contains("multinomial") ? .multinomialParameters : .ordinary, dataFolder: URL(fileURLWithPath: arguments[1]),
    method: arguments.contains("bfgs") ? .bfgs : .newtonRaphson,
    backend: arguments.contains("swift") ? PureSwiftBackend() : LinearAlgebra.defaultBackend
) {
    print("\(key),\(value)")
}
