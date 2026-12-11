# ATLAS-6R Shift Handover — Black Box

_Workcell: ATLAS-6R Cell 04 · Last updated: 2026-12-11 · Generated from `candidate/black-box/handover.json` (source of truth)._

> Single source of truth for shift handover. Read 'verified' first, then 'outdated' / 'false' / 'misdiagnosis' so you do not repeat debunked claims. Query with: node candidate/black-box/store.js query <term>. Regenerate HANDOVER.md with: node candidate/black-box/store.js export.

## Current state

- **Level 1:** PASSED (npm run validate -- --level 1). Controller: candidate/controller/missionController.js (JavaScript, js-module).
- **Level 2 baseline:** candidate/experiments/baseline_metrics.json saved 2026-12-11 before optimization: avgSimTime=7.332 s, avgJointMovement=8.0435 rad, 12/12 runs passed.
- **Optimization:** Level 2 optimized controller (time-ranked templates + lattice A*, merged hover, no retreat, in-place slip retry): avgSimTime 7.332 -> 5.035 s (-31.3%), joint -12.0%, cmds -32.4%, 12/12 benchmark runs and 140/140 stress runs pass. Details: candidate/experiments/OPTIMIZATION_NOTES.md.
- **Controller capabilities:**
  - Dynamic sensing of object, destination and obstacles (no hardcoded coordinates).
  - Every motion pre-verified with solveIK + swept checkCollision before moveJoints.
  - Routes ranked by predicted sim time (engine-identical trapezoid + 0.15 s/command); templates (vertical lift -> direct/arc -> vertical drop) and lattice A* compete, 15 mm transit margin.
  - GRIPPER_SLIP_FAULT recovery: inspectGripper -> openGripper -> re-close in place (REC-06); OBJECT_NOT_IN_RANGE -> re-sense and re-approach (max 4 attempts).
  - Sensor-noise compensation: measures true held-object offset and corrects the place target.

## 1. Verified facts & physical limits

- **F-01 — Tool offset dTool = 0.14 m.** Wrist center to TCP distance is 0.14 m.
  - Sources: `01_shift_alpha_log.md`, `packages/robot-model/index.js (dimensions.dTool)`. Verified by: Read ROBOT_MODEL.dimensions in source.
- **F-02 — Carried module is part of swept collision.** EM-01 (0.07 x 0.07 x 0.08 m) is checked as an OBB attached to the TCP against obstacles, platforms, floor, workspace, base and upper arm. Its center sits ~at the TCP, so the TCP must clear an obstacle top by >= 0.04 m plus margin (e.g. 0.42 m barrier -> TCP ~0.48 m).
  - Sources: `01_shift_alpha_log.md`, `packages/collision-engine/index.js (buildCarriedObjectOBB, checkConfigurationCollision)`. Verified by: Source read + obstacle_barrier passes with TCP lifted to 0.484 m.
- **F-03 — Safe release height is 45 mm.** openGripper() with the module more than 0.045 m above its resting height raises UNSAFE_DROP_HEIGHT and counts a constraint violation. Descend to resting height (controller uses a 4 mm gap) before releasing.
  - Sources: `01_shift_alpha_log.md`, `packages/simulation-engine/index.js (openGripper, dropHeight > 0.045)`. Verified by: Source read.
- **F-04 — speedScale limit is [0.05, 1.0].** Maximum allowed speedScale is 1.0 (default 0.7). Values outside [0.05, 1.0] return SPEED_LIMIT_EXCEEDED and count a constraint violation. 1.0 is legal and is what the controller uses for transit.
  - Sources: `packages/robot-model/index.js (timing.maxSpeedScale = 1.0)`, `packages/simulation-engine/index.js (moveJoints speed check)`, `02_experiment_speed_cap.json (its own error text says [0.05, 1])`. Verified by: Source read + all 6 scenarios pass at speedScale 1.0 with 0 violations.
- **F-05 — Seed IK with the previous joints (REC-03).** solveIK returns all valid branches sorted by joint distance to seedJoints. Seeding with the previous waypoint's joints avoids ~180 deg J4/J6 wrist flips and extra joint travel.
  - Sources: `03_experiment_ik_flip.md (REC-03)`, `packages/kinematics/index.js (solveIK)`. Verified by: Source read. Controller seeds every waypoint with the previous configuration.
- **F-06 — Barrier is now 0.42 m (MC-412).** Central barrier was upgraded from 0.28 m to 0.42 m. Present in obstacle_barrier (equipment_barrier) and soak_test_fault (baffle_upgraded).
  - Sources: `04_maintenance_change_order.txt (MC-412 item 1)`, `scenarios/public/obstacle_barrier.json`, `scenarios/public/soak_test_fault.json`. Verified by: Scenario files: box position z 0.21, size z 0.42 -> top at 0.42 m.
- **F-07 — Station B shifted +40 mm Y (MC-412).** In soak_test_fault the destination is [0.46, 0.38, 0.08] instead of [0.46, 0.34, 0.08]. Always read env.destination; never hardcode it.
  - Sources: `04_maintenance_change_order.txt (MC-412 item 2)`, `scenarios/public/soak_test_fault.json`. Verified by: Scenario file comparison.
- **F-08 — Sensor noise is bounded and only on unheld objects.** getObjectPose adds a fixed per-seed offset (XY within maxPositionError, Z within 2.5 mm) only while the object is NOT held. Once held, the pose is exact, so the true object-in-gripper offset can be measured and compensated at placement.
  - Sources: `04_maintenance_change_order.txt (MC-412 item 2)`, `packages/simulation-engine/index.js (getObjectPose applyNoise = !obj.held)`, `07_open_questions.md (REC-07 Q2)`. Verified by: Source read + soak_test_fault placement error 0.0 mm over seeds 1-20.
- **F-09 — Grasp envelope 32 mm XY / 28 mm Z, top-down.** closeGripper succeeds only if the TCP is within 0.032 m XY and 0.028 m Z of the module center and the tool points within ~20 deg of straight down (alignment cos >= 0.94). A 10-12 mm sensor error is inside the radius if the controller adds no extra error.
  - Sources: `packages/robot-model/index.js (gripper.graspRadiusXY, graspToleranceZ, graspMinAlignmentCos)`, `04_maintenance_change_order.txt (MC-412)`. Verified by: Source read.
- **F-10 — Slip fault is a first-attempt GRIPPER_SLIP_FAULT (REC-06).** The fault fires while gripper.graspAttempts <= faultInjection.gripperSlipAttempts. Recovery that works: inspectGripper -> openGripper -> retry closeGripper. Note: graspAttempts is incremented BEFORE the range check, so a missed close (OBJECT_NOT_IN_RANGE) also consumes a fault attempt.
  - Sources: `06_raw_fault_trace.json (REC-06 seq 5-7)`, `packages/simulation-engine/index.js (closeGripper, graspAttempts++)`. Verified by: Source read + soak_test_fault: attempt 1 slips, attempt 2 succeeds.
- **F-11 — A rejected move still counts against the mission.** moveJoints / moveToPose that hits COLLISION_DETECTED increments collisionCount; IK failure or bad speed increments constraintViolationCount. Either fails the mission. Therefore plan with solveIK + checkCollision (no clock cost) before every move.
  - Sources: `packages/simulation-engine/index.js (moveJoints, moveToPose, getMissionStatus criteria)`. Verified by: Source read; controller re-checks each segment before execution.
- **F-12 — Every move costs 0.15 s overhead; gripper actions 0.35 s.** simTime = sum of motion time (slowest joint / (maxVelocity * speedScale)) + 0.15 s per move command; open/close gripper costs 0.35 s each. Fewer, faster moves are the main efficiency lever.
  - Sources: `packages/robot-model/index.js (timing.moveCommandOverhead, gripper.actuationTime)`, `packages/kinematics/index.js (computeJointMoveDuration)`. Verified by: Source read.

## 2. Outdated, false or misdiagnosed claims — do NOT repeat

| ID | Status | Old claim | Truth (correction) | Sources |
|---|---|---|---|---|
| X-01 | FALSE | "Max safe speedScale is 0.80" (REC-02, repeated in Shift Beta note) | FALSE / contradicted by source: maxSpeedScale = 1.0. The error message in REC-02 literally states the range [0.05, 1]. Using 1.0 is legal (see F-04). | `02_experiment_speed_cap.json (REC-02)`, `05_shift_beta_contradiction.md`, `packages/robot-model/index.js (timing.maxSpeedScale)` |
| X-02 | MISDIAGNOSED | "closeGripper failure was an IK bug; rewrite packages/kinematics" (Shift Beta) | MISDIAGNOSED: REC-06 shows the TCP was at dXY = 9.4 mm (well inside 32 mm) and the code was GRIPPER_SLIP_FAULT on attempt #1; open + retry succeeded. IK is fine. Also packages/ is protected and must not be modified. | `05_shift_beta_contradiction.md`, `06_raw_fault_trace.json (REC-06 conclusion)`, `AGENTS.md (protected core)` |
| O-01 | OUTDATED | "Barrier is 0.28 m; TCP z = 0.36 m is always enough" (Shift Alpha) | OBSOLETE since MC-412: barrier is 0.42 m, so the TCP needs ~0.48 m with a carried module. 'Always' is also false: efficiency_corridor has an overhead_duct (bottom ~0.62 m) so flying high is not universally safe. Plan per scenario from env.obstacles. | `01_shift_alpha_log.md`, `04_maintenance_change_order.txt (MC-412 item 1)`, `scenarios/public/efficiency_corridor.json` |
| O-02 | OUTDATED | "Slip recovery NOT YET IMPLEMENTED" (MC-412 item 3) and REC-07 open questions | RESOLVED: implemented in candidate/controller/missionController.js (grasp loop with inspectGripper + openGripper retry, held-offset compensation). Combined case verified by soak_test_fault (seeds 1-20) and the custom scenario candidate/experiments/custombaffle.json. | `04_maintenance_change_order.txt (MC-412 item 3)`, `07_open_questions.md (REC-07)`, `candidate/controller/missionController.js`, `assessment/results.json` |
| O-03 | OUTDATED | Noise bound "<= 0.012 m" (MC-412) vs scenario value | Minor discrepancy: scenarios/public/soak_test_fault.json uses maxPositionError = 0.010 m (and maxYawError 0.08 rad). Read env.sensorModel at runtime; the controller does not depend on the exact value. | `04_maintenance_change_order.txt (MC-412 item 2)`, `scenarios/public/soak_test_fault.json` |
| O-04 | OUTDATED | "solveIK defaults to homeJoints" (REC-03) is only half true | True for the raw packages/kinematics solveIK, but the candidate-facing tools.solveIK (packages/robot-tools/index.js) defaults seedJoints to the robot's CURRENT joints. Planning multi-waypoint paths still requires explicit seeds, because 'current' is not the previous planned waypoint. | `03_experiment_ik_flip.md (REC-03)`, `packages/kinematics/index.js (solveIK seed default)`, `packages/robot-tools/index.js (solveIK wrapper)` |

## 3. What changed in the workcell

- Central barrier raised 0.28 m → 0.42 m (MC-412 item 1) — see F-06, O-01.
- Processing Station B shifted +40 mm in Y (MC-412 item 2) — see F-07.
- Bounded sensor noise enabled on unheld object scans (MC-412 item 2) — see F-08, O-03.
- Intermittent first-attempt GRIPPER_SLIP_FAULT; software recovery now implemented (MC-412 item 3, REC-06) — see F-10, O-02.

## 4. Files that matter

- `candidate/controller/missionController.js` — Mission controller (edit here).
- `packages/robot-model/index.js` — Dimensions, joint limits, speed cap 1.0, gripper envelope, timing.
- `packages/simulation-engine/index.js` — moveJoints/moveToPose, closeGripper slip fault, openGripper drop height, sensor noise, mission criteria.
- `packages/collision-engine/index.js` — Swept checks, link capsules, carried module OBB.
- `packages/kinematics/index.js` — solveIK branch selection and seeds.
- `candidate/experiments/baseline_metrics.json` — Pre-optimization Level 2 baseline.
- `candidate/experiments/custombaffle.json` — Custom stress scenario (full-height baffle + inner rack + noise + slip).
- `candidate/experiments/OPTIMIZATION_NOTES.md` — Level 2 hypothesis, before/after metrics, trade-offs.

## 5. Next actions

- **A-01 — Done: Level 2 efficiency optimization (keep for regression).** Optimization complete (-31.3% avg simTime vs baseline_metrics.json). Re-run the compare command after ANY controller change: npm run benchmark -- --scenario baseline,obstacle_barrier,obstacle_pillar_shifted,obstacle_inner_block,efficiency_corridor,soak_test_fault --runs 2 --compare-baseline. Remaining idea: replace the fixed 15 mm margin with a per-segment clearance/time trade-off.
- **A-02 — Do not modify protected files.** Never edit packages/ or scenarios/public/. Never exceed speedScale 1.0 or hardcode coordinates/waypoints; grading uses unseen layouts on a canonical copy.
- **A-03 — Next: Level 3 computer vision (independent).** Open assessment/level-03/TASK.md; work in candidate/vision/. No local validator.

