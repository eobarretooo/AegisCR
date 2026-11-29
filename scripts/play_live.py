"""Phase 9: the trained policy playing the live game on MuMu (Training / friendly matches only).
  python scripts/play_live.py --model runs/bc_policy.onnx                 # dry run: decides and logs, never taps
  python scripts/play_live.py --model runs/bc_policy.onnx --tap           # plays
Capture (passive H.264) -> VisionPipeline -> LiveAgent every 250 ms of wall time (the cadence the policy was trained
at) -> PendingActionLedger reserve -> card tap + tile tap. You start each match yourself; the agent acts only while the
screen reads IN_MATCH with a valid HUD. Stop: Ctrl+C or create a file named STOP in the repo root.
Every decision and tap goes to runs/live/<time>.jsonl; the summary reports the measured tap -> on-board delay.
A local web panel (http://127.0.0.1:8765, --panel-port 0 to turn it off) shows the arena, units, HUD, hand, the
opponent belief, the decisions with their reasons and telemetry, live.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DECISION_S = 0.25
RESULT_SETTLE_S = 6.0  # the match HUD must stay gone this long (a banner can hide it); end-screen towers settle crowns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/bc_policy.onnx", help="policy .onnx for --brain aegis (its .json sidecar next to it)")
    ap.add_argument("--tap", action="store_true", help="send taps (default: dry run, decisions are only logged)")
    ap.add_argument("--own-deck", default="", help="comma-separated CanonicalCardID names of our 8 cards")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--max-frame-age-ms", type=float, default=500.0)
    ap.add_argument("--panel-port", type=int, default=8765)
    ap.add_argument("--tower-level", type=int, default=13, help="king tower level of the account (tower max HP)")
    ap.add_argument("--auto", action="store_true", help="with --tap: tap Battle in the lobby and OK after a match")
    ap.add_argument("--matches", type=int, default=0, help="stop after this many matches (0 = until --minutes)")
    ap.add_argument("--max-fps", type=float, default=15.0,
                    help="frames analysed per second (the brain decides 4 times a second; each frame costs CPU)")
    ap.add_argument("--brain", choices=["aegis", "redaelm"], default="aegis",
                    help="aegis = --model through LiveAgent; redaelm = Redaelm47's Hog 2.6 bot.onnx (Hog 2.6 deck only)")
    args = ap.parse_args()

    from aegiscr.capture.source import ScrcpyStreamBridge
    from aegiscr.contracts.geometry import TilePoint
    from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID, CardSlot, ScreenState
    from aegiscr.contracts.schemas import ActionCommand
    from aegiscr.decision.onnx_policy import OnnxPolicyRunner
    from aegiscr.live.adb_input import MUMU_SERIAL, Tapper, card_centre, tile_pixel
    from aegiscr.live.agent import TAP_S, LiveAgent
    from aegiscr.live.navigator import Navigator
    from aegiscr.live.panel import Panel
    from aegiscr.vision.hud import FastHUD
    from aegiscr.vision.pipeline import VisionPipeline

    out_dir = ROOT / "runs" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock, stop = out_dir / ".lock", ROOT / "STOP"
    if lock.exists():
        print(f"refusing: {lock} exists (another agent running?). Delete it if not.")
        return 1
    lock.write_text(str(os.getpid()))
    log_path = out_dir / time.strftime("%Y%m%d-%H%M%S.jsonl")
    log = open(log_path, "w", encoding="utf-8", buffering=1)  # line-buffered: the log survives a killed process
    deck = [CanonicalCardID[n.strip()] for n in args.own_deck.split(",") if n.strip()] or None
    if deck is None and args.brain == "redaelm":  # its deck is fixed: any other card on the board is the enemy's
        deck = [CanonicalCardID(c) for c in ("HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons",
                                             "Fireball", "Log")]
    source = ScrcpyStreamBridge(device_id=MUMU_SERIAL, transport="pyav")  # in-process decode (Build-a-Bot)
    pipeline = VisionPipeline(own_deck=deck, max_frame_age_ms=args.max_frame_age_ms,
                              hud=FastHUD(deck=deck, tower_level=args.tower_level))
    if args.brain == "redaelm":  # Redaelm47's Hog 2.6 brain (BC on ~252k games + 2.6 fine-tune + PPO)
        from types import SimpleNamespace

        from aegiscr.live.redaelm_agent import RedaelmAgent

        red = RedaelmAgent(temperature=args.temperature)

        class _Red:
            def decide(self, st, _age):
                r = red.decide(st, getattr(pipeline, "last_detections", ()), time.monotonic())
                return SimpleNamespace(slot=r.slot, tx=r.tx, ty=r.ty, card=r.card, p_play=1.0 - r.p_wait,
                                       reason=f"{r.reason} (win {r.win:.2f})", vetoes=[], raw=r)
        agent = _Red()
    else:
        red = None
        agent = LiveAgent(OnnxPolicyRunner(args.model, threads=2), temperature=args.temperature)
    tapper = Tapper() if args.tap else None
    print(f"{'LIVE: tapping on ' + MUMU_SERIAL if tapper else 'DRY RUN (no taps)'}; log {log_path}; stop: Ctrl+C or {stop}")
    from aegiscr.vision.inspector import VisionDiagnosticInspector

    inspector = VisionDiagnosticInspector(pipeline=pipeline, target_display_height=720)  # ~1490x786: light to stream
    panel = Panel(args.panel_port, renderer=lambda raw, dets, tracks, st: inspector.render_comparison_frame(
        frame=raw, detections=dets, tracked_entities=tracks, match_state=st)) if args.panel_port else None
    if panel is not None:
        print("panel:", panel.serve())
        panel.update(mode="JOGANDO" if tapper else "SÓ OBSERVANDO (sem toques)")
    frames, t_fps, next_frame_t = 0, time.monotonic(), 0.0

    decisions = plays = 0
    results: list = []
    nav, ending, last_in_match, need_reset = Navigator(), None, None, False

    def crowns_of(st):
        """(ours, theirs): towers each side has destroyed, a king counting 3."""
        down = {(t.team.name, t.slot.name) for t in st.towers if t.is_destroyed or t.hp <= 0}
        taken = lambda team: 3 if (team, "KING") in down else sum(1 for tm, sl in down if tm == team)  # noqa: E731
        return taken("ENEMY"), taken("ALLY")
    next_t, screen, t_end = 0.0, None, time.monotonic() + 60 * args.minutes
    source.start()
    try:
        while time.monotonic() < t_end and not stop.exists():
            wait = next_frame_t - time.monotonic()  # cap the analysed frame rate: the brain decides 4 times a second
            if wait > 0:
                time.sleep(wait)
            next_frame_t = time.monotonic() + 1.0 / args.max_fps
            frame = source.get_latest_frame(timeout_s=0.1)
            t_vis = time.perf_counter()
            state = pipeline.update(frame)
            vision_ms = 1000 * (time.perf_counter() - t_vis)
            if panel is not None and frame is not None:
                frames += 1
                age_now = (time.monotonic_ns() - frame.metadata.monotonic_ns) / 1e9
                fps = frames / max(time.monotonic() - t_fps, 1e-6)
                panel.update(state, frame.data, horizon_s=age_now + TAP_S, detections=getattr(pipeline, "last_detections", ()),
                             tracks=getattr(pipeline, "last_tracks", ()), raw_frame=frame, **{
                    "quadros/s analisados": f"{fps:.1f}", "visão (ms)": f"{vision_ms:.0f}",
                    "idade do quadro (ms)": f"{1000 * age_now:.0f}", "decisões": decisions, "jogadas enviadas": plays})
            now_m = time.monotonic()
            if state.screen_state != screen:
                if state.screen_state == ScreenState.IN_MATCH and ending is not None:
                    ending = None  # the HUD came back within the settle time: same match (banner, animation), go on
                elif state.screen_state == ScreenState.IN_MATCH and need_reset:
                    pipeline.reset()  # a new match: tracker, opponent belief, ledger and match clock start over
                    if red is not None:
                        red.new_match(time.monotonic())
                    need_reset = False
                if screen == ScreenState.IN_MATCH:  # the match HUD is gone: settle the result over the next seconds
                    # Crowns from the frame the match ended on: a falling king reads right at that instant, while the
                    # results screen that follows reads both kings as rubble (three live matches logged "3-3").
                    src = state if state.screen_state == ScreenState.MATCH_OVER else last_in_match
                    ending = [now_m, crowns_of(src) if src is not None else (0, 0)]
                screen = state.screen_state
                print(f"screen: {screen.name}", flush=True)
            if screen == ScreenState.IN_MATCH:
                last_in_match = state
            if ending is not None:
                if now_m - ending[0] >= RESULT_SETTLE_S:
                    acts = pipeline.pending_ledger.all_actions
                    ok = sum(a.status == ActionStatus.CONFIRMED for a in acts)
                    if frame is not None:  # the results screen, kept locally to calibrate reading it
                        cv2.imwrite(str(out_dir / f"end_{time.strftime('%H%M%S')}.jpg"), frame.data)
                    (ours, theirs), ending, last_in_match, need_reset = ending[1], None, None, True
                    nav.match_over(now_m)  # only now: the end is settled, OK may be tapped
                    results.append("win" if ours > theirs else "loss" if theirs > ours else "draw")
                    log.write(json.dumps({"result": results[-1], "crowns": [ours, theirs], "plays_total": plays,
                                          "plays_this_match": len(acts), "confirmed_this_match": ok}) + "\n")
                    rec = f"{results.count('win')}V {results.count('loss')}D {results.count('draw')}E"
                    print(f"MATCH OVER: {results[-1].upper()} {ours}-{theirs}  record {rec}  "
                          f"(plays confirmed {ok}/{len(acts)})", flush=True)
                    if panel is not None:
                        panel.update(**{"partidas": rec})
                    if args.matches and len(results) >= args.matches:
                        break
            if args.auto and tapper is not None and frame is not None:
                xy = nav.step(frame.data, in_match=screen == ScreenState.IN_MATCH or ending is not None, now=now_m)
                if xy is not None:
                    if not tapper.tap(xy):
                        print("nav: adb tap could not be delivered", flush=True)
                    print(f"nav: tap {nav.log[-1][1]} at {xy}", flush=True)
            if screen != ScreenState.IN_MATCH or not state.hud_valid or frame is None:
                continue
            now = time.monotonic()
            if now < next_t:
                continue
            next_t = max(next_t + DECISION_S, now)  # fixed cadence, never a burst to catch up
            age = (time.monotonic_ns() - frame.metadata.monotonic_ns) / 1e9
            t0 = time.perf_counter()
            d = agent.decide(state, age)
            decisions += 1
            row = {"t": state.match_time_s, "clock": state.time_remaining_s, "elixir": state.ally_elixir,
                   "reserved": state.reserved_elixir, "p_play": round(d.p_play, 4), "reason": d.reason,
                   "vetoes": d.vetoes, "age_ms": round(1000 * age), "decide_ms": round(1000 * (time.perf_counter() - t0), 2),
                   # every tracked unit, ours and theirs: [id, card, A/E, x, y, hp fraction, uncertain] (tiles, our frame)
                   "units": [[e.entity_id, e.card_id.value, "A" if e.team.name == "ALLY" else "E", round(e.position.x, 1),
                              round(e.position.y, 1), round(e.hp / e.max_hp, 2) if e.max_hp else None, int(e.is_uncertain)]
                             for e in state.entities if e.kind.name != "TOWER"],
                   "towers": {f"{t.team.name[0]}{t.slot.name[0]}": round(t.hp_ratio, 2) for t in state.towers}}
            if d.slot is not None and getattr(d, "card", None) and state.hand[d.slot].card_id.value != d.card:
                row["reason"] = d.reason = f"skipped: brain thinks slot {d.slot} holds {d.card}"  # never play blind
                d.slot = None
            if d.slot is not None:
                hc = state.hand[d.slot]
                w, h = frame.metadata.width, frame.metadata.height
                card_xy, tile_xy = card_centre(d.slot, w, h), tile_pixel(d.tx, d.ty, w, h)
                cmd = ActionCommand(uuid.uuid4().hex[:12], CardSlot(d.slot), hc.card_id, TilePoint(d.tx + 0.5, d.ty + 0.5),
                                    hc.elixir_cost, created_at_s=state.match_time_s)
                row.update(card=hc.card_id.value, slot=d.slot, tile=[d.tx, d.ty], px=list(tile_xy))
                if tapper is not None:
                    sent = pipeline.pending_ledger.reserve_and_send(cmd, state.ally_elixir, sent_time_s=time.time(),
                                                                    tap_x=tile_xy[0], tap_y=tile_xy[1])
                    if sent is not None and not tapper.play(card_xy, tile_xy):
                        pipeline.pending_ledger.reject_action(cmd.command_id, "adb tap could not be delivered")
                        sent = None
                    plays += int(sent is not None)
                    if red is not None and sent is not None:
                        red.on_play(d.raw, time.monotonic())
                    row["sent"] = sent is not None
                print(f"{state.time_remaining_s:6.1f}s  {'PLAY' if tapper else 'would play'} {hc.card_id.value} "
                      f"tile ({d.tx},{d.ty})  elixir {state.ally_elixir:.1f}  p_play {d.p_play:.2f}  {d.reason}", flush=True)
            log.write(json.dumps(row) + "\n")
            if panel is not None:
                panel.update(**{"decisão (ms)": row["decide_ms"], "p(jogar) agora": f"{d.p_play:.2f}"})
            if panel is not None and (d.slot is not None or d.vetoes):  # waits are 4 / s: only plays and vetoes listed
                m, sec = divmod(int(max(0, state.time_remaining_s)), 60)
                panel.update(decision={"clock": f"{m}:{sec:02d}", "card": row.get("card"), "tile": row.get("tile"),
                                       "reason": d.reason, "vetoes": d.vetoes, "p_play": f"{d.p_play:.2f}"})
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        if tapper is not None:
            tapper.close()
        acts = pipeline.pending_ledger.all_actions
        lags = sorted(a.confirmed_at_s - a.sent_at_s for a in acts if a.status == ActionStatus.CONFIRMED and a.sent_at_s)
        summary = {"results": results, "decisions": decisions, "plays_sent": plays, "confirmed": len(lags),
                   "rejected_or_expired": sum(a.status not in (ActionStatus.CONFIRMED, ActionStatus.SENT) for a in acts),
                   "tap_to_board_s_median": lags[len(lags) // 2] if lags else None}
        log.write(json.dumps({"summary": summary}) + "\n")
        log.close()
        lock.unlink(missing_ok=True)
        print("summary", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
