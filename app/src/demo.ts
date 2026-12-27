/** Development only (never in a build): every state of the screen without a game, http://localhost:1420/?s=discard */
import type { Shell } from "./core";
import type { FromCore, View } from "./protocol";

const hand = ["2m", "3m", "4m", "6m", "5pr", "6p", "7p", "8p", "8p", "3s", "4s", "5s", "E"];
const base: View = {
  type: "view", game: "found", playing: true, room: "friend", sanma: false, riichi: false, my_turn: true, hand, drawn: "9p",
  pick: { action: "discard", tile: "E", tsumogiri: false, score: 1.2, alts: [{ tile: "6m", score: 0.95 }, { tile: "9p", score: 0.6 }, { tile: "8p", score: -2 }] },
  problem: null, suggest: true, auto: false, auto_next: false,
};
const call = { my_turn: false, drawn: null };
export const STATES: Record<string, Partial<View>> = {
  discard: {},
  tsumogiri: { pick: { ...base.pick!, tile: "9p", tsumogiri: true, alts: [] } },
  riichi: { pick: { ...base.pick!, action: "riichi", alts: [] } },
  pon: { ...call, pick: { action: "pon", target: "8p", set: ["8p", "8p", "8p"], then: "E", alts: [] } },
  chi: { ...call, pick: { action: "chi", target: "7m", set: ["5m", "6m", "7m"], then: "E", alts: [] } },
  kan: { ...call, pick: { action: "kan", target: "8p", set: ["8p", "8p", "8p", "8p"], then: null, alts: [] } },
  ron: { ...call, pick: { action: "ron", target: "3s", set: [], then: null, alts: [] } },
  pass: { ...call, pick: { action: "pass", target: "3s", set: [], then: null, alts: [] } },
  tsumo: { pick: { action: "tsumo", alts: [] } },
  wait: { ...call, pick: null },
  called: { ...call, pick: null, hand: hand.slice(3) },
  reached: { ...call, pick: null, riichi: true },
  idle: { playing: false, hand: [], drawn: null, pick: null, room: "unknown" },
  missing: { game: "missing", playing: false, hand: [], drawn: null, pick: null, room: "unknown" },
  sanma: { sanma: true, pick: null },
  problem: { problem: "read_failed", pick: null },
  auto: { auto: true, auto_next: true },
  autowin: { auto: true, auto_next: true, pick: { action: "tsumo", alts: [] } },
  autowait: { ...call, auto: true, pick: null },
  off: { suggest: false, pick: null },
};

export function demo(got: (m: FromCore) => void): Shell {
  const q = new URLSearchParams(location.search);
  const s = q.get("s") ?? "discard";
  let v: View = { ...base, ...STATES[s] };
  let first = true;
  const put = (d: Partial<View>) => got((v = { ...v, ...d }));
  return {
    start() {
      if (s === "starting") return;
      if (s === "gone") return got({ type: "exit" });
      got({ type: "ready", protocol: 1, advisor: "Mortal", auto: true });
      put({});
      if (s === "ranked") {
        put({ room: "ranked" });
        got({ type: "auto", on: false, code: "ranked", text: "" });
      }
    },
    send(m) {
      if (m.cmd === "suggest") put(first ? { ...STATES[s] } : { suggest: m.on, pick: m.on ? { ...base, ...STATES[s] }.pick : null });
      else if (m.cmd === "auto") {
        put({ auto: first ? !!STATES[s]?.auto : m.on });
        first = false;
      }
      else put({ suggest: false, auto: false, pick: null });
    },
    shape() {}, minimize() {}, close() {},
  };
}
