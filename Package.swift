// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MacFan",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "MacFanApp", targets: ["MacFanApp"]),
        .executable(name: "MacFanHelper", targets: ["MacFanHelper"]),
        .library(name: "MacFanCore", targets: ["MacFanCore"]),
    ],
    dependencies: [],
    targets: [
        .target(
            name: "MacFanCore",
            dependencies: [],
            path: "MacFanCore",
            swiftSettings: [
                .define("MACFAN_CORE"),
            ]
        ),
        .executableTarget(
            name: "MacFanApp",
            dependencies: ["MacFanCore"],
            path: "MacFanApp",
            exclude: ["Info.plist", "MacFanApp.entitlements", "Resources/README.txt", "Resources/MacFanRotor.svg"],
            resources: [
                .copy("Resources/FanPolicy.mlpackage")
            ],
            swiftSettings: [
                .define("MACFAN_APP"),
            ]
        ),
        .testTarget(
            name: "MacFanTests",
            dependencies: ["MacFanApp", "MacFanCore"],
            path: "Tests"
        ),
        .executableTarget(
            name: "MacFanHelper",
            dependencies: ["MacFanCore"],
            path: "MacFanHelper",
            exclude: ["Info.plist", "MacFanHelper.entitlements"],
            swiftSettings: [
                .define("MACFAN_HELPER"),
            ]
        ),
    ]
)
