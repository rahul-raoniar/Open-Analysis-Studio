import Foundation
import OASCore

/// Fits CMP models with a random intercept. Docs/Maths.md, section 14, *Starting values* and *When σ is zero*.
extension Estimator {
    /// The matrix of log ν: a constant in the CMP model.
    func dispersionMatrix(_ x: Matrix, _ second: Matrix?) -> Matrix {
        family == .cmp ? Matrix(columns: [x.column(0)]) : second ?? design.second!.x
    }

    /// `near` holds the parameters of a similar model, with log σ.
    func fitCMPGroups(_ x: Matrix, second: Matrix?, isReduced: Bool, near: [Double]?) throws -> Result {
        let z = dispersionMatrix(x, second), slack = 1e-6
        // Its value counts also where ν falls to zero, which a random intercept can prevent.
        let ordinary = try fit(x, second: second, as: family, isReduced: true)
        let likelihood = CMPGroupsLikelihood(x: x, offset: design.exposure?.map { log($0) }, z: z, y: design.y, groups: design.groups,
                                             count: design.groupNames.count, backend: backend)
        var failure: (any Error)?
        /// A climb that ends at σ = 0 or is lost gives nothing. One in which ν falls to zero gives the value there without parameters.
        func climb(_ start: [Double]) throws -> (result: Result, start: [Double])? {
            do {
                let result = try maximize(SteadyObjective(likelihood, z: z, first: x.columns, logs: [x.columns + z.columns]), family, from: start, isReduced: true,
                                          boundary: z.columns == 1 ? x.columns : nil, second: z)
                return result.value > ordinary.value + slack ? (result, start) : nil
            } catch let error as ModelError {
                failure = failure ?? error
                return nil
            }
        }
        if isReduced, let near, !ordinary.parameters.isEmpty {
            // Usually the maximum lies close to that of the full model. It counts if a climb from elsewhere agrees.
            let ends = try [near, ordinary.parameters + [log(0.5)]].map(climb)
            if let first = ends[0]?.result, let second = ends[1]?.result, abs(first.value - second.value) < slack { return first }
        }

        var starts: [[Double]] = ordinary.parameters.isEmpty ? [] : [0.5, 1.2].map { ordinary.parameters + [log($0)] }
        // The Poisson model with a random intercept has ν = 1.
        var poisson = self
        poisson.family = .poisson
        poisson.isMain = false
        let equal = [Double](repeating: 0, count: z.columns)
        if let known = try? poisson.fit(x, isReduced: true), known.parameters.count == x.columns + 1 {
            starts.append(Array(known.parameters.dropLast()) + equal + [known.parameters.last!])
        } else if isCancelled() { throw CancellationError() }
        if let near { starts.append(near) }
        if starts.isEmpty { starts = [try fit(x, as: .poisson).parameters + equal + [log(0.5)]] }
        var ends = try starts.compactMap(climb)
        if ends.isEmpty, !ordinary.parameters.isEmpty, !(likelihood.slopeAtZero(ordinary.parameters) <= 0) {
            // If the groups differ, some σ above zero fits better, however small.
            ends = try [0.1, 0.02].compactMap { try climb(ordinary.parameters + [log($0)]) }
        }
        guard let top = ends.max(by: { $0.result.value < $1.result.value }) else {
            if isReduced { return Result(parameters: [], value: ordinary.value, covariance: Matrix(rows: 0, columns: 0), iterations: 0) }
            // Without a random intercept ν can fall to zero as well, and then σ is not the reason.
            if ordinary.parameters.isEmpty { _ = try fit(x, second: second, as: family) }
            if let failure, !(likelihood.slopeAtZero(ordinary.parameters) <= 0) { throw failure }
            throw ModelError.noGroupVariation(groupName, useInstead: family)
        }
        var best = top.result
        if best.parameters.isEmpty, !isReduced {
            // The full model needs estimates, and this says why there are none.
            _ = try maximize(SteadyObjective(likelihood, z: z, first: x.columns, logs: [x.columns + z.columns]), family, from: top.start,
                             boundary: z.columns == 1 ? x.columns : nil, second: z)
            throw ModelError.didNotConverge
        }
        best.hasSeveralPeaks = ends.contains { !$0.result.parameters.isEmpty && abs($0.result.value - best.value) > 1e-4 }
        return best
    }

    /// Whether the counts of a group vary as Poisson, or by the same ν in every row; both models have the random effects.
    func dispersionTest(_ result: Result) throws -> SignificanceTest? {
        guard family.isCMP, design.random != nil || design.randomParameters != nil else { return nil }
        var simpler = self
        simpler.family = family == .cmp ? .poisson : .cmp
        simpler.isMain = false
        var near: [Double]?
        if design.randomParameters != nil {
            // The parameters of the simpler model: without those of log ν, or with its average.
            let k = design.x.columns, z = dispersionMatrix(design.x, nil), p = result.parameters
            let average = (0..<z.rows).reduce(0) { sum, i in sum + (0..<z.columns).reduce(0) { $0 + z[i, $1] * p[k + $1] } } / Double(z.rows)
            near = Array(p.prefix(k)) + (family == .cmp ? [] : [average]) + Array(p.dropFirst(k + z.columns))
        }
        let value = try simpler.fit(design.x, isReduced: true, near: near).value
        return SignificanceTest(likelihoodRatio: 2 * (result.value - value), df: family == .cmp ? 1 : design.second!.x.columns - 1)
    }
}

/// Keeps each step of a climb from moving any log ν by more than 1, or log σ up by more than 1. With random slopes the diagonal of Γ takes the place of σ. Newton's first steps can overshoot to a ν in
/// the hundreds, where the integrals take far longer. The maximum is the same.
struct SteadyObjective: GroupedObjective {
    private let base: any GroupedObjective, z: Matrix, first: Int, logs: [Int]
    private let last = Last()

    private final class Last: @unchecked Sendable { var point: [Double]? }

    /// `logs` are the places of the logarithms of standard deviations.
    init(_ base: any GroupedObjective, z: Matrix, first: Int, logs: [Int]) {
        (self.base, self.z, self.first, self.logs) = (base, z, first, logs)
    }

    var parameterCount: Int { base.parameterCount }

    private func isFar(_ p: [Double]) -> Bool {
        guard let last = last.point else { return false }
        for k in logs where last[k].isFinite && p[k] - last[k] > 1 { return true }
        for i in 0..<z.rows {
            var change = 0.0
            for j in 0..<z.columns { change += z[i, j] * (p[first + j] - last[first + j]) }
            if abs(change) > 1 { return true }
        }
        return false
    }

    func value(at p: [Double]) -> Double { isFar(p) ? -.infinity : base.value(at: p) }
    /// The optimizer only asks for the slopes at points it moves to.
    func gradient(at p: [Double]) -> [Double] {
        last.point = p
        return base.gradient(at: p)
    }
    func hessian(at p: [Double]) -> Matrix { base.hessian(at: p) }
    func effects(at p: [Double]) -> [[Double]] { base.effects(at: p) }
    func slopeAtZero(_ p: [Double]) -> Double { base.slopeAtZero(p) }
}

/// Refuses steps that are too long, as `SteadyObjective` does, for models with random parameters.
struct SteadySteps: Objective {
    private let base: DirectObjective, allows: ([Double], [Double]) -> Bool
    private let last = Last()

    private final class Last { var point: [Double]? }

    init(base: DirectObjective, allows: @escaping ([Double], [Double]) -> Bool) { (self.base, self.allows) = (base, allows) }

    var parameterCount: Int { base.parameterCount }
    func value(at p: [Double]) -> Double { last.point.map { allows($0, p) } ?? true ? base.value(at: p) : -.infinity }
    func gradient(at p: [Double]) -> [Double] {
        last.point = p
        return base.gradient(at: p)
    }
    func hessian(at p: [Double]) -> Matrix { base.hessian(at: p) }
}
