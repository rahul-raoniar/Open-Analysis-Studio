import Foundation
import OASData
import Testing
@testable import OASModels

/// The numbers are compared with R and Python in ReferenceTests. These cover the choices around them.
@Suite struct HypothesisTestTests {
    private func columns(_ values: [Double?], _ groups: [String]) -> [DataColumn] {
        [DataColumn(id: 0, name: "y", cells: values.map { $0.map(Cell.number) ?? .empty }), DataColumn(id: 1, name: "g", cells: groups.map(Cell.text))]
    }

    @Test func everyTestSaysWhatIsMissing() {
        for test in HypothesisTest.allCases { #expect(throws: TestProblem.self) { try TestChoice(test).run([]) } }
    }

    @Test func counterpartsAreOfTheOtherKind() {
        for test in HypothesisTest.allCases {
            for other in test.counterparts { #expect(other.family == test.family || test == .twoProportions); #expect(other != test) }
        }
        #expect(HypothesisTest.welchT.counterparts.allSatisfy { $0.isParametric == false })
        #expect(HypothesisTest.kruskalWallis.counterparts.allSatisfy { $0.isParametric == true })
    }

    @Test func missingRowsAreCounted() throws {
        var choice = TestChoice(.welchT)
        (choice.variable, choice.group) = (0, 1)
        let data = columns([1, 2, 4, nil, 5, 7, 9, 8], ["a", "a", "a", "a", "b", "b", "b", "b"]), result = try choice.run(data)
        #expect(result.groups.map(\.count) == [3, 4])
        #expect(result.notes.contains { if case .rowsLeftOut(1) = $0 { true } else { false } })
        // Swapping the groups turns the sign, and nothing else.
        (choice.firstGroup, choice.secondGroup) = ("b", "a")
        let swapped = try choice.run(data)
        #expect(abs(swapped.rows[0].value + result.rows[0].value) < 1e-12 && abs(swapped.p! - result.p!) < 1e-12)
    }

    @Test func oneSidedHalvesTogetherMakeOne() throws {
        var choice = TestChoice(.oneSampleT)
        choice.variable = 0
        choice.reference = 3
        let data = columns([1, 2, 4, 6, 5, 7], [String](repeating: "a", count: 6))
        choice.alternative = .less
        let less = try choice.run(data).p!
        choice.alternative = .greater
        #expect(abs(less + (try choice.run(data).p!) - 1) < 1e-12)
    }

    @Test func constantValuesAreRefused() {
        var choice = TestChoice(.oneSampleT)
        choice.variable = 0
        #expect(throws: TestProblem.self) { try choice.run(columns([2, 2, 2], ["a", "a", "a"])) }
    }
}
