import SwiftUI

/// Shared by the main window and popover; AppState owns progress and dismissal.
struct SetupGuideView: View {
    @Environment(AppState.self) private var state

    private struct Page {
        let title: String
        let icon: String
        let introduction: String
        let steps: [(title: String, detail: String)]
    }

    private let pages: [Page] = [
        Page(title: "Welcome to MacFan", icon: "fan.fill",
             introduction: "MacFan adds airflow when the built-in microphone detects enough background sound to mask a small increase in fan noise.",
             steps: [
                ("Start in Observe", "This version supports the 14-inch 2021 M1 Max MacBook Pro. Observe shows temperatures and fan speeds while macOS controls both fans."),
                ("Plug in to use MacFan", "On battery, MacFan stops measuring and leaves both fans to macOS. Plugging in resumes monitoring with fresh readings. Interrupted calibrations must be restarted manually."),
                ("Check your profile", "If fan measurements are already loaded, skip calibration. Otherwise open Calibrate to measure this Mac’s fans."),
                ("Come back whenever you like", "You can skip this introduction or turn off automatic reminders. The ? button always opens the guide again.")
             ]),
        Page(title: "Microphone access", icon: "mic.fill",
             introduction: "MacFan needs to hear the room to measure background and fan noise.",
             steps: [
                ("Allow access when prompted", "After you leave this guide, macOS may ask to let MacFan use your microphone. Choose Allow to enable sound measurements."),
                ("What stays on your Mac", "Observe and Adaptive save local decision logs without audio. Calibration records the selected microphones, including room sounds. Nothing is uploaded."),
                ("Already chose Don’t Allow?", "Enable MacFan in System Settings → Privacy & Security → Microphone. Then choose Retry Microphone in Observe.")
             ]),
        Page(title: "Measure your fans once", icon: "waveform",
             introduction: "The built-in microphone is enough. If this Mac has a saved profile, skip this step.",
             steps: [
                ("Prepare the Mac", "Choose Calibrate and install the helper. Use a quiet room and keep the Mac idle with its vents clear."),
                ("Use the built-in mic", "Choose Built-in mic only, then Start Automatic Fan Calibration. The first step briefly runs both fans at full speed."),
                ("Let it finish", "MacFan measures both fans at several speeds and saves the sound curve automatically. No listening test is needed.")
             ]),
        Page(title: "Try Adaptive", icon: "fan",
             introduction: "Watch the first predictions in Observe before enabling fan control.",
             steps: [
                ("Check your setup", "Open Observe. Predictions start after about five seconds. Boosts require a minute of readings."),
                ("Check the helper", "In Observe, choose Install Helper or Update Helper if prompted. Approve the macOS administrator request. An update keeps your fan measurements."),
                ("Choose Adaptive", "MacFan subtracts its own fan sound from the microphone signal. Steady background sound can cover extra cooling. As it fades, MacFan lowers the boost or returns control to macOS. The fans can take a moment to slow down."),
                ("Stop at any time", "Choose System to return fan control to macOS and turn off the microphone. Observe turns the microphone back on.")
             ])
    ]

    var body: some View {
        let page = pages[state.setupGuideStep]
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    HStack {
                        Image(systemName: page.icon).font(.title).foregroundStyle(.blue)
                            .accessibilityHidden(true)
                        Spacer()
                        Text("Step \(state.setupGuideStep + 1) of \(pages.count)")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Text(page.title).font(.title2.bold()).accessibilityAddTraits(.isHeader)
                    Text(page.introduction).font(.body)
                    ForEach(page.steps.indices, id: \.self) { index in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(page.steps[index].title).font(.subheadline.bold())
                            Text(page.steps[index].detail)
                                .font(.subheadline).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .id(state.setupGuideStep) // Reset scroll position for each page.
            Divider()
            VStack(spacing: 12) {
                HStack {
                    Button("Back") { state.setupGuideStep -= 1 }
                        .disabled(state.setupGuideStep == 0)
                    Spacer()
                    if state.setupGuideStep == pages.count - 1 {
                        Button("Open Observe") {
                            state.dismissSetupGuide(.completed)
                            state.setMode(.observe)
                        }
                        .buttonStyle(.borderedProminent)
                        .keyboardShortcut(.defaultAction)
                    } else {
                        Button("Next") { state.setupGuideStep += 1 }
                            .buttonStyle(.borderedProminent)
                            .keyboardShortcut(.defaultAction)
                    }
                }
                HStack {
                    Button("Skip for now") { state.dismissSetupGuide(.skipForNow) }
                    Spacer()
                    Button("Never show again") { state.dismissSetupGuide(.neverShowAgain) }
                }
                .buttonStyle(.borderless)
                .font(.caption)
            }
            .padding(16)
        }
    }
}
