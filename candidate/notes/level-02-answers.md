# Level 2 — Engineering Answers

## 1. Black Box Design

The Black Box lives in `candidate/black-box/` and has three parts:
- **`handover.json`** is the persistent source of truth. Every entry has an id, a `kind` (`verified` / `outdated` / `false` / `misdiagnosis` / `action`), a statement, a `correction` for anything debunked, and **mandatory citations** to shift records or source files.
- **`store.js`** reads and writes the JSON with atomic writes. It implements `saveEntry`, `listEntries`, `queryEntries` and `exportHandover`, plus a CLI (`node candidate/black-box/store.js query speed`). `saveEntry` refuses an entry with no citation, or an outdated/false entry with no correction.
- **`HANDOVER.md`** is generated from the JSON.

I chose JSON + Markdown because both are diff-able in Git, need no dependencies, and survive restarts. A fresh LLM can read `HANDOVER.md` directly, and a script can query the JSON.

## 2. Contradictions Caught

- **REC-02 / Shift Beta "max speedScale is 0.80" is false.** `packages/robot-model/index.js` sets `timing.maxSpeedScale = 1.0`. REC-02's own error message says `[0.05, 1]`, and the record admits `verifiedAgainstSource: false`. Every scenario runs at 1.0 with 0 violations.
- **Shift Beta's "IK bug, rewrite packages/kinematics" is a misdiagnosis.** In REC-06 the grasp was at dXY = 9.4 mm, well inside the 32 mm envelope, with code `GRIPPER_SLIP_FAULT`, and open + retry succeeded. `soak_test_fault` reproduces this: attempt 1 slips, attempt 2 grasps.
- **Shift Alpha's "0.28 m barrier, z = 0.36 m is always enough" is outdated.** MC-412 raised it to 0.42 m, and the scenario JSON confirms it.
- **Smaller corrections:**
  - MC-412 gives a 12 mm noise bound, but the scenario uses 10 mm.
  - REC-03's "solveIK defaults to homeJoints" is only true for the raw kinematics package. `tools.solveIK` defaults to the current joints.

## 3. Optimization Hypothesis & Result

**Bottleneck:** In the Level 1 baseline, routes were ranked by a joint-distance proxy, and there were redundant commands: a fixed hover stop, a retreat move, and a back-off on slip retry. Each command costs 0.15 s plus an acceleration-dominated short move.

**Change:** I rank every candidate by predicted sim time, using a copy of the engine's trapezoid model plus 0.15 s per command. Templates and lattice A* compete on that time. I also merged the hover into the lift, removed the retreat, and re-close in place after a slip.

**Result** (`--compare-baseline`):

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| Avg simTime | 7.332 s | 5.035 s | −31.3 % |
| Avg joint movement | 8.04 rad | 7.08 rad | −12.0 % |
| Avg commands | 11.8 | 8.0 | −32.4 % |

`efficiency_corridor` went from 8.995 s to 5.206 s. Per-scenario numbers are in `candidate/experiments/OPTIMIZATION_NOTES.md`.

## 4. Trade-Offs & Continuity

**Trade-offs:**
- The vertical approach and lift now start as low as 5 cm above the module center instead of a fixed 10 cm.
- The arm no longer retreats after release.
- `obstacle_inner_block` uses slightly more joint travel (6.33 → 6.85 rad) in exchange for less time.

I kept the 15 mm transit clearance margin and pre-check every segment. Reliability stayed at 140/140 stress runs (7 scenarios × 20 seeds).

**Continuity:** `HANDOVER.md` answers the three handover questions directly: verified facts, debunked claims with corrections, and changes, files and next steps. <!-- TODO (candidate): paste HANDOVER.md into a fresh AI chat, ask "What is the max speedScale and why did the first grasp fail in soak tests?", and record here how well it answered. -->
