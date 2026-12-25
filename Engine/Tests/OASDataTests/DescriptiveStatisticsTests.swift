import Testing
@testable import OASData

@Suite struct DescriptiveStatisticsTests {
    @Test func smallSamples() throws {
        #expect(NumericSummary([]) == nil)
        let one = try #require(NumericSummary([4]))
        #expect(one.standardDeviation == nil && one.skewness == nil)
        #expect(one.lowerQuartile == 4 && one.median == 4 && one.upperQuartile == 4)
        let same = try #require(NumericSummary([0.1, 0.1, 0.1]))
        #expect(same.mean == 0.1 && same.standardDeviation == 0 && same.skewness == nil)
        let two = try #require(NumericSummary([3, 1]))
        #expect(two.lowerQuartile == 1.5 && two.median == 2 && two.upperQuartile == 2.5)
    }

    /// Large values that differ only a little must not lose their variation.
    @Test func keepsDigits() throws {
        let summary = try #require(NumericSummary([1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]))
        #expect(summary.mean == 1e9 + 10)
        #expect(abs(summary.standardDeviation! - 30.0.squareRoot()) < 1e-12)
        #expect(summary.skewness == 0)
    }

    @Test func missingValuesAreLeftOut() throws {
        let numbers = DataColumn(id: 0, name: "x", cells: [.number(1), .text("NA"), .number(4), .empty])
        #expect(numbers.numericSummary?.count == 2)
        #expect(numbers.numericSummary?.mean == 2.5)
        let text = DataColumn(id: 0, name: "g", cells: [.text("b"), .text("a"), .empty, .text("b")])
        #expect(text.numericSummary == nil)
        #expect(text.levels == ["a", "b"] && text.levelCounts == [1, 2])
    }
}
