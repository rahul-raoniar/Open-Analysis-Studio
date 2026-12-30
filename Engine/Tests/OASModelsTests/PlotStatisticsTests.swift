import OASModels
import Testing

struct PlotStatisticsTests {
    @Test func wholeNumbersStandInTheMiddleOfTheirBins() throws {
        let rooms: [Double] = [1, 2, 2, 3, 5, 7], few = try #require(PlotStatistics.wholeNumberBins(rooms, suggested: 13))
        #expect(few.bins == 7 && few.range == 0.5...7.5)
        #expect(PlotStatistics.histogram(rooms, bins: few.bins, over: few.range).map(\.count) == [1, 2, 1, 0, 1, 0, 1])
        #expect(PlotStatistics.histogram(rooms, bins: few.bins, over: few.range).map { ($0.lower + $0.upper) / 2 } == [1, 2, 3, 4, 5, 6, 7])
    }

    @Test func manyWholeNumbersShareBinsEvenly() throws {
        let many = (0...99).map(Double.init), wide = try #require(PlotStatistics.wholeNumberBins(many, suggested: 9))
        #expect(wide.bins == 9 && wide.range == -0.5...107.5)
        #expect(PlotStatistics.histogram(many, bins: wide.bins, over: wide.range).map(\.count) == [12, 12, 12, 12, 12, 12, 12, 12, 4])
        let chosen = try #require(PlotStatistics.wholeNumberBins(many, suggested: 9, chosen: 20))
        #expect(PlotStatistics.histogram(many, bins: chosen.bins, over: chosen.range).allSatisfy { $0.count == 5 })
    }

    @Test func otherNumbersKeepTheirOwnBins() throws {
        #expect(PlotStatistics.wholeNumberBins([1, 2.5], suggested: 5) == nil)
        #expect(PlotStatistics.wholeNumberBins([], suggested: 5) == nil)
        #expect(try #require(PlotStatistics.wholeNumberBins([4, 4], suggested: 5)).bins == 1)
        // Three bins of three numbers each, not of two, three and two.
        let three = try #require(PlotStatistics.wholeNumberBins((1...7).map(Double.init), suggested: 5, chosen: 3))
        #expect(three.bins == 3 && three.range == 0.5...9.5)
        // Never more bins than numbers.
        #expect(try #require(PlotStatistics.wholeNumberBins([1, 3], suggested: 5, chosen: 20)).bins == 3)
    }
}
