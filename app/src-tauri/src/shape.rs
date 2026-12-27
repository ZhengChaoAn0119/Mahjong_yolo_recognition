//! The window's two shapes, each with its own remembered place.
use crate::window;
use std::sync::Mutex;
use tauri::{AppHandle, LogicalSize, Manager, PhysicalPosition, State};

const PANEL: LogicalSize<f64> = LogicalSize { width: 380.0, height: 600.0 };
const CAPSULE: LogicalSize<f64> = LogicalSize { width: 320.0, height: 72.0 };

#[derive(Default)]
pub struct Shape(Mutex<Places>);

#[derive(Default)]
struct Places {
    compact: bool,
    at: [Option<PhysicalPosition<i32>>; 2],
}

fn file(app: &AppHandle) -> Option<std::path::PathBuf> {
    Some(app.path().app_config_dir().ok()?.join("window.json"))
}

fn note(app: &AppHandle, p: &mut Places) {
    let w = window(app);
    if w.is_minimized().unwrap_or(false) {
        return; // Windows reports a place far off the screen
    }
    if let Ok(at) = w.outer_position() {
        p.at[p.compact as usize] = Some(at);
    }
}

pub fn remember(app: &AppHandle) {
    let state = app.state::<Shape>();
    let mut p = state.0.lock().unwrap();
    note(app, &mut p);
    save(app, &p);
}

fn save(app: &AppHandle, p: &Places) {
    let at: Vec<_> = p.at.iter().map(|a| a.map(|a| [a.x, a.y])).collect();
    if let Some(f) = file(app) {
        let _ = std::fs::create_dir_all(f.parent().unwrap());
        let _ = std::fs::write(f, serde_json::json!(at).to_string());
    }
}

/// Shows the panel where it was last.
pub fn start(app: &AppHandle) {
    let saved: [Option<[i32; 2]>; 2] =
        file(app).and_then(|f| std::fs::read_to_string(f).ok()).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    let at = saved.map(|a| a.map(|[x, y]| PhysicalPosition { x, y }));
    app.state::<Shape>().0.lock().unwrap().at = at;
    place(app, at[0], PANEL);
    let _ = window(app).show();
}

/// Moves there if a screen still shows that place; the capsule's first place is the top middle of the screen.
fn place(app: &AppHandle, at: Option<PhysicalPosition<i32>>, size: LogicalSize<f64>) {
    let w = window(app);
    let screens = w.available_monitors().unwrap_or_default();
    let seen = |p: &PhysicalPosition<i32>| {
        screens.iter().any(|m| {
            let k = m.scale_factor();
            let (l, t) = (m.position().x, m.position().y);
            let (r, b) = (l + m.size().width as i32, t + m.size().height as i32);
            p.x >= l - 40 && p.y >= t - 8 && p.x + (size.width * k) as i32 <= r + 40 && p.y + (60.0 * k) as i32 <= b
        })
    };
    if let Some(p) = at.filter(seen) {
        let _ = w.set_position(p);
    } else if size.height == CAPSULE.height {
        if let Ok(Some(m)) = w.current_monitor() {
            let x = m.position().x + (m.size().width as i32 - (size.width * m.scale_factor()) as i32) / 2;
            let _ = w.set_position(PhysicalPosition { x, y: m.position().y + (12.0 * m.scale_factor()) as i32 });
        }
    }
}

#[tauri::command]
pub fn shape(app: AppHandle, state: State<Shape>, compact: bool) {
    let mut p = state.0.lock().unwrap();
    if p.compact == compact {
        return;
    }
    note(&app, &mut p);
    save(&app, &p);
    p.compact = compact;
    let w = window(&app);
    let size = if compact { CAPSULE } else { PANEL };
    // the capsule floats over the game and must not take the keyboard or the foreground from it
    let _ = w.set_always_on_top(compact);
    let _ = w.set_focusable(!compact);
    let _ = w.set_size(size);
    place(&app, p.at[compact as usize], size);
}
