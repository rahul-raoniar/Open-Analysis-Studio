import SwiftUI

@main
struct OpenAnalysisStudioApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        Window("Open Analysis Studio", id: "main") {
            ContentView(model: model)
                .frame(minWidth: 940, minHeight: 560)
                .onOpenURL { model.open($0) }
        }
        .defaultSize(width: 1240, height: 780)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Excel File…") { model.isChoosingFile = true }
                    .keyboardShortcut("o")
            }
        }
    }
}
