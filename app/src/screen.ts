/** From what is known to what is shown: one headline, one line under it, one picture. No DOM here. */
import type { Pick, Reason, View } from "./protocol";
import { tileName } from "./tiles";

export type Mode = "off" | "suggest" | "auto";

export interface State {
  core: "starting" | "running" | "gone";
  canAuto: boolean;
  view: View | null;
  /** why auto-play stopped or waits, until the mode changes */
  why: Reason;
}

export interface Screen {
  link: string;
  title: string;
  sub: string;
  /** tiles of the picture; null = one lying face down */
  art: (string | null)[];
  /** the tile of `art` taken from another player, drawn apart from mine */
  called: number;
  tone: "idle" | "answer" | "quiet" | "win";
  alts: { tile: string; weight: number }[];
  hand: string[];
  drawn: string | null;
  /** the tile to cut, marked in the hand */
  cut: string | null;
}

export function mode(v: View | null): Mode {
  return v?.auto ? "auto" : v?.suggest ? "suggest" : "off";
}

const WHY: Record<Exclude<Reason, "">, [string, string]> = {
  ranked: ["段位場不能自動打牌", "已經停下來，只會顯示建議"],
  lost_focus: ["自動打牌停下來了", "遊戲視窗不在最前面，準備好再開一次"],
  error: ["自動打牌停下來了", "發生問題，請再開一次"],
  no_model: ["無法自動打牌", "缺少牌效模型，只會顯示建議"],
  covered: ["有視窗擋住遊戲", "移開後會自動繼續"],
};
const CALL = { chi: "吃", pon: "碰", kan: "槓", ron: "榮和", pass: "跳過" } as Record<string, string>;

function answer(p: Pick, v: View): Partial<Screen> {
  if (p.target) {
    if (p.action === "pass") return { title: "跳過", sub: `不叫${tileName(p.target)}`, art: [p.target], tone: "quiet" };
    // my own tiles first, then the called one by itself: side by side, a pon read as a kan
    const art = [...(p.set ?? [])].sort(order);
    if (art.length) art.splice(art.indexOf(p.target), 1);
    art.push(p.target);
    const sub = p.then ? `之後打${tileName(p.then)}` : p.action === "ron" ? `和${tileName(p.target)}` : `叫${tileName(p.target)}`;
    return { title: CALL[p.action] ?? p.action, sub, art, called: art.length - 1, tone: p.action === "ron" ? "win" : "answer", cut: p.then ?? null };
  }
  switch (p.action) {
    case "tsumo":
      return { title: "自摸", sub: "和牌了", art: [v.drawn], tone: "win" };
    case "kan":
      return { title: "槓", sub: "按下遊戲裡的「槓」", art: [v.drawn], tone: "answer" };
    case "abort":
      return { title: "九種九牌", sub: "這局流掉比較好", art: [v.drawn], tone: "answer" };
  }
  const t = p.tile!;
  const best = p.score ?? 0;
  return {
    title: p.action === "riichi" ? "立直" : `打${tileName(t)}`,
    sub: p.action === "riichi" ? `打${tileName(t)}` : p.tsumogiri ? "剛摸到的這張" : "手裡的這張",
    art: [t], tone: "answer", cut: t,
    // the advisor's scores differ by tenths where a choice is close
    alts: p.alts.map((a) => ({ tile: a.tile, weight: Math.exp((a.score - best) * 2) })).filter((a) => a.weight > 0.05),
  };
}

/** The same reason in one line, for beside the mode switch: it never hides an answer. */
export const whyLine = (w: Reason) => (w ? WHY[w][0] : "");

export function order(a: string, b: string): number {
  const key = (t: string) => ("mps".includes(t[1] ?? "?") ? "mps".indexOf(t[1]) * 10 + +t[0] + (t[2] ? -0.5 : 0) : 30 + "ESWNPFC".indexOf(t));
  return key(a) - key(b);
}

export function screen(s: State): Screen {
  const v = s.view;
  const m = mode(v);
  const base: Screen = {
    link: "", title: "", sub: "", art: [null], called: -1, tone: "idle", alts: [], hand: v?.hand ?? [], drawn: v?.drawn ?? null, cut: null,
  };
  const say = (title: string, sub: string, more: Partial<Screen> = {}) => ({ ...base, title, sub, ...more });
  if (s.core === "gone") return say("助手停止了", "重新啟動就能繼續", { hand: [], drawn: null });
  if (s.core === "starting" || !v) return say("正在準備", "第一次開啟會久一點", { hand: [], drawn: null });
  base.link = v.game === "missing" ? "未連上遊戲" : v.sanma && v.playing ? "三人麻將" : v.room === "friend" ? "友人房" : v.room === "ranked" ? "段位場" : "已連上遊戲";
  if (v.guard === false) base.link += "・防護關閉";
  if (v.rec) base.link += "・錄影中";
  if (v.game === "missing") return say("請打開雀魂", "找到遊戲視窗就會自動連上");
  if (v.sanma && v.playing) return say("暫不支援三人麻將", "四人麻將才有建議和自動打牌");
  if (s.why && (m !== "auto" ? !v.pick : s.why === "covered")) return say(...WHY[s.why]);
  if (!v.playing) return say("等牌局開始", m === "auto" ? (v.guard === false ? "進入牌桌後會自己打" : "進入友人房後會自己打") : m === "off" ? "先在下面選一個模式" : "輪到你時，這裡會顯示該打哪張");
  if (m === "off") return say("沒有開啟建議", "在下面選一個模式");
  if (v.problem) return say("這一手看不清楚", "移開擋住遊戲的視窗，或把遊戲放大");
  if (m === "auto" && v.guard !== false && v.room !== "friend" && !v.pick) return say("還不能自動打", "只在友人房對電腦時使用");
  if (v.pick) return { ...base, ...answer(v.pick, v) };
  if (v.riichi) return say("立直中", "摸到什麼就打什麼，等著和牌");
  return v.my_turn ? say("想一下", "正在算這一手") : say("等別人打牌", m === "auto" ? "輪到你時會自己打" : "輪到你時會馬上告訴你");
}
