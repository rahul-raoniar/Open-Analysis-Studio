import Testing
@testable import OASCore

@Suite struct ParallelTests {
    @Test func leavesCoresFree() {
        #expect([1, 2, 4, 8, 10].map(Parallel.workers) == [1, 1, 3, 6, 8])
    }

    @Test func keepsTheOrder() {
        for count in [0, 1, 7, 1000, 20_001] {
            #expect(Parallel.map(count, cost: 10_000) { $0 * 3 } == (0..<count).map { $0 * 3 })
        }
        // Values that own memory.
        #expect(Parallel.map(500, cost: 10_000) { [String($0)] } == (0..<500).map { [String($0)] })
    }
}
