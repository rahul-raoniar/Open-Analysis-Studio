import SwiftUI

@main
struct OpenAnalysisStudioApp: App {
    @State private var model = AppModel()
    @State private var help = HelpState()

    var body: some Scene {
        Window("Open Analysis Studio", id: "main") {
            ContentView(model: model, help: $help)
                .frame(minWidth: 940, minHeight: 560)
                .onOpenURL { model.open($0) }
        }
        .defaultSize(width: 1240, height: 780)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Data File or Saved Models…") { model.isChoosingFile = true }
                    .keyboardShortcut("o")
                Button("Save Fitted Models…") { model.save(model.fitted) }
                    .keyboardShortcut("s")
                    .disabled(model.fitted.isEmpty)
                Button("Remove Data", action: model.askToRemoveData)
                    .disabled(model.file == nil)
            }
            CommandGroup(replacing: .appInfo) { AboutCommand() }
            CommandGroup(replacing: .help) { HelpCommands(state: $help) }
        }
        Window("Help", id: HelpWindow.id) {
            HelpWindow(state: $help).environment(model).frame(minWidth: 640, minHeight: 420)
        }
        .defaultSize(width: 860, height: 640)
        .commandsRemoved()
        .defaultLaunchBehavior(.suppressed)
        Window("About Open Analysis Studio", id: AboutWindow.id) { AboutWindow() }
            .windowResizability(.contentSize)
            .commandsRemoved()
            .defaultLaunchBehavior(.suppressed)
    }
}
