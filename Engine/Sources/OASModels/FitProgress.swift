import Foundation
import Synchronization

/// How far a fit has come. It is written by the calculation, from any thread, and can be read at any time.
/// Nothing in the calculation depends on it.
public final class FitProgress: Sendable {
    /// The parts of a fit, in the order in which they are done.
    public enum Stage: Int, CaseIterable, Sendable {
        /// The model itself, with the simpler ones it needs for its starting values.
        case model
        /// The models without one variable, for the tests.
        case tests
        /// Averages over the draws.
        case effects
    }

    public struct Snapshot: Sendable, Equatable {
        /// The models to fit in each stage, known from the start. Empty until then.
        public fileprivate(set) var planned: [Stage: Int] = [:]
        public fileprivate(set) var finished: [Stage: Int] = [:]
        /// Steps uphill so far, in all models.
        public fileprivate(set) var steps = 0
        /// The log-likelihood at each of the latest steps of the current climb. Only for the first stage: the tests can run side by side.
        public fileprivate(set) var climb: [Double] = []

        public var stages: [Stage] { Stage.allCases.filter { planned[$0, default: 0] > 0 } }
        /// The first stage with something left to do.
        public var stage: Stage? { stages.first { finished[$0, default: 0] < planned[$0]! } }
        public var plannedCount: Int { planned.values.reduce(0, +) }
        public var finishedCount: Int { finished.values.reduce(0, +) }
    }

    /// The steps kept for the drawing of a climb.
    static let longestClimb = 120

    private let state = Mutex(Snapshot())
    /// Every model that was reported, to check the plan against.
    let reported = Mutex<[Stage: Int]>([:])
    public init() {}

    public var snapshot: Snapshot { state.withLock { $0 } }

    func plan(_ counts: [Stage: Int]) { state.withLock { $0.planned = counts.filter { $0.value > 0 } } }

    /// One more model is done. Never more than were planned.
    func finish(_ stage: Stage) {
        reported.withLock { $0[stage, default: 0] += 1 }
        state.withLock { $0.finished[stage] = min($0.planned[stage, default: 0], $0.finished[stage, default: 0] + 1) }
    }

    /// Everything in this stage is done, also what turned out not to be needed.
    func complete(_ stage: Stage) {
        state.withLock {
            $0.finished[stage] = $0.planned[stage]
            $0.climb = []
        }
    }

    func startClimb() { state.withLock { $0.climb = [] } }

    /// A step uphill, with the log-likelihood there if it is to be drawn.
    func step(_ value: Double?) {
        state.withLock {
            $0.steps += 1
            guard let value, value.isFinite else { return }
            $0.climb.append(value)
            if $0.climb.count > Self.longestClimb { $0.climb.removeFirst() }
        }
    }
}
