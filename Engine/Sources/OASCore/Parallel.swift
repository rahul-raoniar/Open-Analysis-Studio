import Foundation
public import Synchronization

/// Spreads independent work over the processor cores, leaving some free for other programs.
public enum Parallel {
    /// Two cores stay free, or one on a computer with four or fewer.
    public static func workers(cores: Int) -> Int { max(1, cores - (cores > 4 ? 2 : 1)) }

    @usableFromInline static let workerCount: Int = {
        // Set to 1 to compare timings and results without parallel work.
        if let text = ProcessInfo.processInfo.environment["OAS_WORKERS"], let n = Int(text), n > 0 { return n }
        return workers(cores: ProcessInfo.processInfo.activeProcessorCount)
    }()

    /// Below this much work, starting the threads takes longer than it saves.
    @usableFromInline static let worthwhile = 8000

    /// `body` for 0..<count, in order. `cost` is the work in one item, where 1 is a few
    /// arithmetic operations. The result is the same however many cores are used.
    /// `body` runs on several threads at once and must not change shared state.
    @inlinable public static func map<T>(_ count: Int, cost: Int, _ body: (Int) -> T) -> [T] {
        let threads = min(workerCount, count)
        guard threads > 1, count * cost >= worthwhile else { return (0..<count).map(body) }
        // Many small pieces, each taken by the next thread that is free, so that slow stretches are shared.
        let pieces = min(count, threads * 8), next = Atomic(0)
        return [T](unsafeUninitializedCapacity: count) { buffer, initialized in
            // Safe: every thread fills its own places, and `body` changes nothing shared.
            nonisolated(unsafe) let start = buffer.baseAddress!
            nonisolated(unsafe) let body = body
            DispatchQueue.concurrentPerform(iterations: threads) { _ in
                while true {
                    let piece = next.wrappingAdd(1, ordering: .relaxed).oldValue
                    guard piece < pieces else { return }
                    for i in (piece * count / pieces)..<((piece + 1) * count / pieces) {
                        (start + i).initialize(to: body(i))
                    }
                }
            }
            initialized = count
        }
    }
}
