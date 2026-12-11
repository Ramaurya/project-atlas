# Level 2 — Optimization Notes

Baseline captured **before** any optimization (Level 1 controller), saved in `candidate/experiments/baseline_metrics.json`:

```
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --save-baseline
```

## Diagnosis (where the Level 1 time went)

The timing model in `packages/robot-model/index.js` (`computeJointMoveDuration`, `timing.moveCommandOverhead`) has three parts:
- Each move costs a per-joint trapezoidal motion time, set by the slowest joint.
- Every move command adds a fixed **0.15 s** overhead.
- Every gripper action costs **0.35 s**.

The Level 1 controller wasted time in four ways:

1. **Routes ranked by a joint-distance proxy, not by time.** Joint distance plus a 0.12 penalty per move ignores acceleration and which joint is the bottleneck. The lattice A* was only a fallback, even when it found faster routes. In Level 1 tests the lattice did the pillar scenario in 6.75 s against the template's 8.30 s.
2. **A separate fixed 10 cm hover stop** before every descent and after every lift. Each one is an extra command plus a short acceleration-dominated move.
3. **A retreat move after release.** It isn't required for mission success.
4. **Slip recovery backed off to hover and descended again.** That is 2 extra moves, even though a slip leaves the module and the TCP unchanged (REC-06).

## Hypothesis

If routes are ranked by *predicted sim time*, every candidate competes, and redundant commands are removed, then `simTime` drops sharply with no loss of reliability. Every segment is still verified with `checkCollision` before it runs.

## Changes (`candidate/controller/missionController.js`)

| # | Change | Expected effect |
|---|---|---|
| 1 | Time model that copies the engine (trapezoid per joint + 0.15 s per command) used to rank all candidates | Picks routes that are actually fastest |
| 2 | Templates and lattice A* always both run; the fastest collision-free result wins | e.g. the pillar and corridor scenarios use the lattice route |
| 3 | Hover stop merged into the route: a vertical lift goes straight to cruise height *h*, with *h* searched from object + 5 cm upward | −1 or −2 commands per leg |
| 4 | Retreat after release removed | −1 command |
| 5 | Slip fault: `openGripper()` then re-close in place | −2 moves in `soak_test_fault` |
| 6 | Approach speed 0.8 → 1.0 (still within the engine cap, black-box F-04) | Faster descents |

Unchanged:
- The 15 mm transit safety margin (0 mm is used only if no route exists with it).
- Vertical approach and departure at both stations.
- Sensor-offset compensation.
- Every move is pre-verified with `checkCollision`.

## Results (`--compare-baseline`, seeds 100–101, soak seed 77 in validator)

| Scenario | simTime before → after | joint (rad) before → after | cmds before → after |
|---|---|---|---|
| baseline | 5.1295 → **4.1398** | 5.743 → 5.010 | 8 → 7 |
| obstacle_barrier | 6.5653 → **4.8901** | 8.309 → 7.914 | 10 → 7 |
| obstacle_pillar_shifted | 8.2990 → **5.4187** | 10.453 → 7.487 | 13 → 9 |
| obstacle_inner_block | 6.1872 → **4.9596** | 6.325 → 6.854 ⚠ | 10 → 7 |
| efficiency_corridor | 8.9950 → **5.2064** | 8.515 → 7.080 | 15 → 9 |
| soak_test_fault | 8.8158 → **5.5963** | 8.916 → 8.135 | 15 → 9 |
| **Average** | **7.332 → 5.035 s (−31.3 %)** | **8.04 → 7.08 (−12.0 %)** | **11.8 → 8.0 (−32.4 %)** |

Reliability after the change:
- **140 / 140** runs pass: 7 scenarios (including `candidate/experiments/custombaffle.json`) × seeds 1–20.
- 0 collisions, 0 violations, 0.0 mm placement error.
- Worst planning wall-time is 3.7 s, against the 15 s runner timeout.

## Trade-offs accepted

- **Time over joint travel.** The objective is sim time, so `obstacle_inner_block` now uses slightly *more* joint movement (6.33 → 6.85 rad) because the faster route moves several joints in parallel.
- **Lower hover.** The vertical approach and lift are now as short as 5 cm above the module center, instead of a fixed 10 cm. They are still collision-checked at 0 mm, because the module rests 4 mm above the trimmed platform.
- **No retreat.** The arm ends the mission parked just above the placed module.
- **Planning compute.** Running the lattice A* every time costs about 2–3.7 s of wall time; sim time is unaffected.
- **Safety margin kept.** Dropping the 15 mm margin would allow tighter, faster routes. That was rejected to keep robustness against unseen layouts.

## Reproduce

```
npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline
```
