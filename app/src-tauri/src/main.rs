//! The shell: one window (panel or capsule) and the core process behind it. No game logic here.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod core;
mod shape;

use tauri::{AppHandle, Emitter, Manager, RunEvent, WebviewWindow};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, ShortcutState};

pub fn window(app: &AppHandle) -> WebviewWindow {
    app.get_webview_window("main").expect("main window")
}

#[tauri::command]
fn minimize(app: AppHandle) {
    let _ = window(&app).minimize();
}

#[tauri::command]
fn quit(app: AppHandle) {
    shape::remember(&app);
    app.exit(0);
}

fn main() {
    tauri::Builder::default()
        // a second start only brings the first one forward: two cores would fight over the mouse
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            let w = window(app);
            let _ = w.unminimize();
            let _ = w.set_focus();
        }))
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, key, event| {
                    if event.state() == ShortcutState::Pressed {
                        let what = if key.key == Code::F6 { "auto" } else { "shape" };
                        let _ = app.emit("key", what);
                    }
                })
                .build(),
        )
        .manage(core::Core::default())
        .manage(shape::Shape::default())
        .setup(|app| {
            // taken by another program: the buttons still do it
            for key in ["F6", "F9"] {
                if let Err(e) = app.global_shortcut().register(key) {
                    eprintln!("{key}: {e}");
                }
            }
            // screen grabs leave the window out, so it may lie over the game. Off only to photograph it in tests.
            if cfg!(debug_assertions) && std::env::var_os("MAJSOUL_UI_VISIBLE").is_some() {
                window(app.handle()).set_content_protected(false)?;
            }
            shape::start(app.handle());
            Ok(())
        })
        // closed by Alt+F4 or from the taskbar
        .on_window_event(|w, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                shape::remember(w.app_handle());
            }
        })
        .invoke_handler(tauri::generate_handler![core::core_start, core::core_send, shape::shape, minimize, quit])
        .build(tauri::generate_context!())
        .expect("cannot start")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                app.state::<core::Core>().end();
            }
        });
}
