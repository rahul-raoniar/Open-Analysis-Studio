import Foundation
import OASData
import OASDistributions

/// Every distribution fitted to its own column of distributions.csv.
func distributionReport(_ table: DataTable, _ out: (String, Double) -> Void) throws {
    for column in table.columns {
        guard let kind = DistributionKind(rawValue: column.name) else { continue }
        let fit = try FittedDistribution(kind, (column.numbers ?? []).compactMap { $0 }), key = "distributions.\(kind.rawValue)."
        for (i, e) in fit.estimates.enumerated() {
            out("\(key)estimate[\(i)]", e.value)
            if let se = e.standardError { out("\(key)se[\(i)]", se) }
        }
        out(key + "logLik", fit.logLikelihood)
        out(key + "aic", fit.aic)
        out(key + "aicc", fit.aicc)
        out(key + "bic", fit.bic)
        if let t = fit.chiSquared {
            out(key + "chi2", t.statistic)
            out(key + "df", Double(t.cells - 1 - fit.estimates.count))
            if let p = t.p { out(key + "p", p) }
        }
        if let d = fit.distances {
            out(key + "ks", d.kolmogorovSmirnov)
            out(key + "cvm", d.cramerVonMises)
            if let ad = d.andersonDarling { out(key + "ad", ad) }
            for (q, x) in zip([0.01, 0.5, 0.95], fit.quantiles([0.01, 0.5, 0.95])) { out("\(key)quantile[\(q)]", x) }
        }
    }
}
