"""Read a live-play log (runs/live/*.jsonl) as a story: every unit's path, enemy pushes and how we answered them.
  python scripts/analyze_live.py                    # the latest log
  python scripts/analyze_live.py runs/live/X.jsonl --paths
Per match:
- tower HP over time (when each tower lost HP, and how much);
- every enemy push that crossed the river: when, which lane, which units, whether we played on that side within
  RESPONSE_S, and whether a tower lost HP while it was there;
- our plays by lane and by role (bridge / back / centre);
- with --paths, each unit's path (one point every ~2 s) from first to last sighting.
Positions are tiles in our frame: x 0-18 left to right, y 0 our back row, river at y 15-17.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

RIVER_Y = 16.0
RESPONSE_S = 4.0
TOWER_XY = {"AL": (3.5, 6.5), "AR": (14.5, 6.5), "AK": (9.0, 3.0), "EL": (3.5, 25.5), "ER": (14.5, 25.5), "EK": (9.0, 29.0)}


def mmss(clock: float) -> str:
    m, s = divmod(int(max(0, clock)), 60)
    return f"{m}:{s:02d}"


def lane(x: float) -> str:
    return "esquerda" if x < 9 else "direita"


def matches(rows):
    cur = []
    for r in rows:
        if "result" in r:
            yield cur, r
            cur = []
        elif "clock" in r:
            cur.append(r)
    if cur:
        yield cur, None


def analyse(rows, result, paths: bool) -> None:
    print("=" * 78)
    print(f"Partida: {len(rows)} decisões, de {mmss(rows[0]['clock'])} a {mmss(rows[-1]['clock'])}; "
          f"resultado {result['result'] if result else '(não terminou no log)'} {result['crowns'] if result else ''}")
    if not rows or "units" not in rows[0]:
        print("  (log antigo, sem posições das tropas)")
        return
    # towers
    print("\nTorres (vida restante):")
    prev = {}
    for r in rows:
        for k, v in r["towers"].items():
            if k in prev and v < prev[k] - 0.04:
                print(f"  {mmss(r['clock'])}  torre {k}: {prev[k]:.2f} -> {v:.2f}")
            prev[k] = v
    # tracks
    tracks = defaultdict(list)
    for r in rows:
        for uid, card, team, x, y, hp, unc in r["units"]:
            tracks[(uid, card, team)].append((r["clock"], x, y, hp, unc))
    plays = [r for r in rows if r.get("card") and r.get("sent", True)]
    # enemy pushes: an enemy track that reaches our half
    print("\nAtaques inimigos que cruzaram o rio, e a nossa resposta:")
    pushes = []
    for (uid, card, team), pts in tracks.items():
        if team != "E" or len(pts) < 3 or all(u for *_, u in pts):
            continue
        cross = next((p for p in pts if p[2] < RIVER_Y), None)
        if cross is None:
            continue
        pushes.append((cross[0], card, cross[1], pts))
    answered = 0
    for clock, card, x, pts in sorted(pushes, key=lambda p: -p[0]):
        side = lane(x)
        near = [p for p in plays if clock + 1.0 >= p["clock"] >= clock - RESPONSE_S and lane(p["tile"][0] + 0.5) == side]
        deepest = min(pts, key=lambda p: p[2])
        hit = [k for k, (tx, ty) in TOWER_XY.items() if k[0] == "A" and abs(deepest[1] - tx) < 3.5 and abs(deepest[2] - ty) < 4]
        answered += bool(near)
        resp = ", ".join(f"{p['card']} em ({p['tile'][0]},{p['tile'][1]}) {mmss(p['clock'])}" for p in near) or "NENHUMA"
        print(f"  {mmss(clock)}  {card:14} entrou na {side:8} em ({x:.1f}); chegou até y={deepest[2]:.1f}"
              f"{' JUNTO À TORRE ' + hit[0] if hit else ''}  ->  resposta: {resp}")
    if pushes:
        print(f"  => {answered}/{len(pushes)} ataques tiveram resposta na mesma ponte em até {RESPONSE_S:.0f} s")
    # our plays
    print("\nNossas jogadas:")
    by = defaultdict(int)
    for p in plays:
        tx, ty = p["tile"]
        role = "ponte/ataque" if ty >= 12 else ("fundo" if ty <= 4 else "centro/defesa")
        by[(lane(tx + 0.5), role)] += 1
    for (ln, role), n in sorted(by.items()):
        print(f"  {ln:8} {role:14} {n}")
    if paths:
        print("\nPercurso de cada tropa (um ponto a cada ~2 s):")
        for (uid, card, team), pts in sorted(tracks.items(), key=lambda kv: -kv[1][0][0]):
            if len(pts) < 3:
                continue
            step = max(1, len(pts) // 8)
            route = " -> ".join(f"({x:.0f},{y:.0f})" for _, x, y, *_ in pts[::step])
            print(f"  {'nosso ' if team == 'A' else 'inimigo'} {card:14} #{uid}  {mmss(pts[0][0])}-{mmss(pts[-1][0])}  {route}"
                  f"  vida final {pts[-1][3]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=None)
    ap.add_argument("--paths", action="store_true")
    args = ap.parse_args()
    path = args.log or sorted(glob.glob("runs/live/*.jsonl"))[-1]
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    print("log:", path)
    for ms, result in matches(rows):
        if ms:
            analyse(ms, result, args.paths)


if __name__ == "__main__":
    main()
