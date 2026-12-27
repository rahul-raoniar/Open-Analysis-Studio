import Foundation
import OASData
import Testing
@testable import OASModels

/// Expected values from pandas, with resample() and rolling().
@Suite struct TimeSeriesTests {
    private let times: [Double] = [45250.5, 45259.25, 45261.291666666664, 45272.625, 45274.375, 45276.958333333336, 45280.375, 45282.083333333336, 45307.833333333336, 45311.083333333336, 45315.5, 45324.375, 45338.833333333336, 45343.416666666664, 45345.458333333336, 45363.625, 45367.25, 45381.583333333336, 45385.708333333336, 45388.958333333336, 45391.083333333336, 45392.875, 45403.208333333336, 45420.5, 45430.75, 45436.916666666664, 45441.666666666664, 45446.166666666664, 45454.208333333336, 45467.458333333336, 45484.416666666664, 45496.5, 45507.625, 45522.208333333336, 45527.791666666664, 45535.583333333336, 45564.0, 45565.083333333336, 45576.166666666664, 45581.458333333336, 45582.916666666664, 45585.375, 45588.333333333336, 45589.583333333336, 45625.125, 45648.833333333336, 45652.5, 45653.958333333336, 45672.083333333336, 45685.041666666664, 45686.083333333336, 45689.791666666664, 45691.958333333336, 45697.708333333336, 45698.833333333336, 45701.75, 45729.541666666664, 45737.083333333336, 45739.75, 45749.583333333336]
    private let values: [Double] = [39.0, 35.0, 38.0, 1.0, 2.0, 25.0, 17.0, 22.0, 46.0, 10.0, 26.0, 16.0, 15.0, 40.0, 8.0, 16.0, 6.0, 8.0, 14.0, 35.0, 29.0, 22.0, 9.0, 40.0, 40.0, 12.0, 3.0, 16.0, 8.0, 40.0, 26.0, 25.0, 15.0, 25.0, 48.0, 12.0, 38.0, 1.0, 16.0, 46.0, 43.0, 5.0, 42.0, 42.0, 23.0, 19.0, 49.0, 47.0, 34.0, 20.0, 11.0, 46.0, 14.0, 28.0, 34.0, 12.0, 16.0, 37.0, 10.0, 34.0]

    @Test func weeks() {
        let counts = TimeSeries.points(times, values, by: .week, .count), sums = TimeSeries.points(times, values, by: .week, .sum)
        #expect(counts.map(\.time) == [45250.0, 45257.0, 45264.0, 45271.0, 45278.0, 45285.0, 45292.0, 45299.0, 45306.0, 45313.0, 45320.0, 45327.0, 45334.0, 45341.0, 45348.0, 45355.0, 45362.0, 45369.0, 45376.0, 45383.0, 45390.0, 45397.0, 45404.0, 45411.0, 45418.0, 45425.0, 45432.0, 45439.0, 45446.0, 45453.0, 45460.0, 45467.0, 45474.0, 45481.0, 45488.0, 45495.0, 45502.0, 45509.0, 45516.0, 45523.0, 45530.0, 45537.0, 45544.0, 45551.0, 45558.0, 45565.0, 45572.0, 45579.0, 45586.0, 45593.0, 45600.0, 45607.0, 45614.0, 45621.0, 45628.0, 45635.0, 45642.0, 45649.0, 45656.0, 45663.0, 45670.0, 45677.0, 45684.0, 45691.0, 45698.0, 45705.0, 45712.0, 45719.0, 45726.0, 45733.0, 45740.0, 45747.0])
        #expect(counts.map(\.value) == [1.0, 2.0, 0.0, 3.0, 2.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0, 0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 3.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 2.0, 2.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0])
        #expect(sums.map(\.value) == [39.0, 73.0, 0.0, 28.0, 39.0, 0.0, 0.0, 0.0, 56.0, 26.0, 16.0, 0.0, 15.0, 48.0, 0.0, 0.0, 22.0, 0.0, 8.0, 49.0, 51.0, 9.0, 0.0, 0.0, 40.0, 40.0, 12.0, 3.0, 16.0, 8.0, 0.0, 40.0, 0.0, 26.0, 0.0, 25.0, 15.0, 0.0, 25.0, 48.0, 12.0, 0.0, 0.0, 0.0, 38.0, 1.0, 16.0, 94.0, 84.0, 0.0, 0.0, 0.0, 0.0, 23.0, 0.0, 0.0, 19.0, 96.0, 0.0, 0.0, 34.0, 0.0, 77.0, 42.0, 46.0, 0.0, 0.0, 0.0, 16.0, 47.0, 0.0, 34.0])
    }

    @Test func months() {
        let counts = TimeSeries.points(times, values, by: .month, .count), sums = TimeSeries.points(times, values, by: .month, .sum)
        #expect(counts.map(\.time) == [45231.0, 45261.0, 45292.0, 45323.0, 45352.0, 45383.0, 45413.0, 45444.0, 45474.0, 45505.0, 45536.0, 45566.0, 45597.0, 45627.0, 45658.0, 45689.0, 45717.0, 45748.0])
        #expect(counts.map(\.value) == [2.0, 6.0, 3.0, 4.0, 3.0, 5.0, 4.0, 3.0, 2.0, 4.0, 2.0, 6.0, 1.0, 3.0, 3.0, 5.0, 3.0, 1.0])
        #expect(sums.map(\.value) == [74.0, 105.0, 82.0, 79.0, 30.0, 109.0, 95.0, 64.0, 51.0, 100.0, 39.0, 194.0, 23.0, 115.0, 65.0, 134.0, 63.0, 34.0])
    }

    @Test func quarters() {
        let counts = TimeSeries.points(times, values, by: .quarter, .count), sums = TimeSeries.points(times, values, by: .quarter, .sum)
        #expect(counts.map(\.time) == [45200.0, 45292.0, 45383.0, 45474.0, 45566.0, 45658.0, 45748.0])
        #expect(counts.map(\.value) == [8.0, 10.0, 12.0, 8.0, 10.0, 11.0, 1.0])
        #expect(sums.map(\.value) == [179.0, 191.0, 268.0, 190.0, 332.0, 262.0, 34.0])
    }

    @Test func years() {
        let counts = TimeSeries.points(times, values, by: .year, .count), sums = TimeSeries.points(times, values, by: .year, .sum)
        #expect(counts.map(\.time) == [44927.0, 45292.0, 45658.0])
        #expect(counts.map(\.value) == [8.0, 40.0, 12.0])
        #expect(sums.map(\.value) == [179.0, 981.0, 296.0])
    }

    @Test func daysAndMovingAverage() {
        let days = TimeSeries.points(times, values, by: .day, .sum), means = TimeSeries.movingAverage(days.map(\.value), over: 7)
        #expect(days.count == 500 && days.map(\.value).reduce(0, +) == 1456.0)
        #expect(means.prefix(6).allSatisfy { $0 == nil } && means.count == days.count)
        #expect(abs(means[403]! - 16.428571428571427) < 1e-12)
        #expect(abs(means.last!! - 4.857142857142857) < 1e-12)
    }

    /// Every day from 1900 to 2100, against the text that dates are shown as.
    @Test func calendar() {
        for day in 61...73_415 {
            let date = ExcelDate(serial: Double(day)).description, time = Double(day) + 0.5
            for period in [TimePeriod.month, .year, .day] { if !date.hasPrefix(period.name(of: period.index(of: time))) { Issue.record("\(date)") } }
            for period in TimePeriod.allCases {
                let k = period.index(of: time)
                if !(period.start(of: k) <= time && period.start(of: k + 1) > time) { Issue.record("\(date), \(period)") }
            }
        }
        #expect(TimePeriod.quarter.name(of: TimePeriod.quarter.index(of: 45_000)) == "2023 Q1")
        #expect(TimePeriod.hour.name(of: TimePeriod.hour.index(of: 45_000.6)) == "2023-03-15 14:00")
    }

    @Test func meansLeaveOutEmptyPeriods() {
        let points = TimeSeries.points([45_000, 45_000, 45_003], [1, 3, 5], by: .day, .mean)
        #expect(points.map(\.value) == [2, 5] && points.map(\.time) == [45_000, 45_003])
        #expect(TimeSeries.points([2, 1, 2], nil, by: nil, .count).map(\.value) == [1, 2])
    }
}
