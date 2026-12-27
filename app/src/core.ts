/** The link to the app's shell (src-tauri). In a plain browser (vite dev) the demo stands in for it. */
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { FromCore, ToCore } from "./protocol";

export interface Shell {
  start(): void;
  send(msg: ToCore): void;
  shape(compact: boolean): void;
  minimize(): void;
  close(): void;
}

export async function connect(got: (m: FromCore) => void, key: (k: "auto" | "shape") => void): Promise<Shell> {
  if (import.meta.env.DEV && !isTauri()) return (await import("./demo")).demo(got);
  await listen<string>("core", (e) => {
    try {
      got(JSON.parse(e.payload));
    } catch {
      console.warn("core:", e.payload);
    }
  });
  await listen<"auto" | "shape">("key", (e) => key(e.payload));
  return {
    start: () => void invoke("core_start").catch((e) => got({ type: "error", text: String(e) })),
    send: (msg) => void invoke("core_send", { line: JSON.stringify(msg) }).catch(() => got({ type: "exit" })),
    shape: (compact) => void invoke("shape", { compact }),
    minimize: () => void invoke("minimize"),
    close: () => void invoke("quit"),
  };
}
