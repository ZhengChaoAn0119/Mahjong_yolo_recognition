//! The core process (core_service.py, or its packaged form): JSON lines in and out. It ends when its stdin closes,
//! so auto-play never outlives this window, even after a crash.
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
pub struct Core {
    stdin: Mutex<Option<ChildStdin>>,
    pid: AtomicU32,
    /// which start this is: what an earlier core still says is dropped
    run: AtomicU64,
}

impl Core {
    pub fn end(&self) {
        self.stdin.lock().unwrap().take();
    }
}

/// Packaged: core/core.exe beside this program. In development: the repository's core_service.py.
fn command() -> Result<Command, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let packed = exe.with_file_name("core").join("core.exe");
    if packed.exists() {
        let mut c = Command::new(&packed);
        c.current_dir(packed.parent().unwrap());
        return Ok(c);
    }
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if !cfg!(debug_assertions) || !root.join("core_service.py").exists() {
        return Err(format!("missing {}", packed.display()));
    }
    // dev_settings.json, the developer's own file, may name the Python to use: {"python": "C:/.../python.exe"}
    let own = std::fs::read_to_string(root.join("dev_settings.json")).ok();
    let own = own.and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    let python = own.as_ref().and_then(|v| v["python"].as_str()).unwrap_or("python");
    let mut c = Command::new(python);
    c.arg("core_service.py").current_dir(root).env("PYTHONIOENCODING", "utf-8");
    if let Ok(dir) = std::env::var("MAJSOUL_REPLAY") {
        c.args(["--replay", &dir, "--replay-hold", &std::env::var("MAJSOUL_REPLAY_HOLD").unwrap_or_else(|_| "1.5".into())]);
    }
    Ok(c)
}

#[tauri::command]
pub fn core_start(app: AppHandle, core: State<Core>) -> Result<(), String> {
    core.end();
    let run = core.run.fetch_add(1, Ordering::SeqCst) + 1;
    let mut cmd = command()?;
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
    cmd.stderr(if cfg!(debug_assertions) { Stdio::inherit() } else { Stdio::null() });
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000); // CREATE_NO_WINDOW
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    core.pid.store(child.id(), Ordering::SeqCst);
    *core.stdin.lock().unwrap() = child.stdin.take();
    let out = child.stdout.take().ok_or("no stdout")?;
    std::thread::spawn(move || {
        let current = || app.state::<Core>().run.load(Ordering::SeqCst) == run;
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if !current() {
                break;
            }
            let _ = app.emit("core", line);
        }
        let _ = child.wait();
        if current() {
            let _ = app.emit("core", r#"{"type":"exit"}"#);
        }
    });
    Ok(())
}

#[cfg(windows)]
#[link(name = "user32")]
extern "system" {
    fn AllowSetForegroundWindow(pid: u32) -> i32;
}

#[tauri::command]
pub fn core_send(line: String, core: State<Core>) -> Result<(), String> {
    // the user just clicked here, so this window is in front: let the core bring the game forward again
    #[cfg(windows)]
    unsafe {
        AllowSetForegroundWindow(core.pid.load(Ordering::SeqCst));
    }
    let mut pipe = core.stdin.lock().unwrap();
    let pipe = pipe.as_mut().ok_or("no core")?;
    writeln!(pipe, "{line}").and_then(|_| pipe.flush()).map_err(|e| e.to_string())
}
