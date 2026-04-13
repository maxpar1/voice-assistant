//
//  ContentView.swift
//  voice-assistant
//
//  Created by Max on 11/13/25.
//

import SwiftUI

struct ContentView: View {
    @StateObject private var voice = VoiceSessionService()

    var body: some View {
        Group {
            if voice.isLoggedIn {
                TabView {
                    NavigationView {
                        AIView(voice: voice)
                    }
                    .tabItem {
                        Label("AI", systemImage: "house.fill")
                    }

                }
            } else {
                NavigationView {
                    AIView(voice: voice)
                }
            }
        }
    }
}

#Preview {
    ContentView()
}
