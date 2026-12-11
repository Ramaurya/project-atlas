# Level 1 — Engineering Answers

## 1. Language & Routing Approach

I used **JavaScript** (`js-module`, `candidate/controller/missionController.js`). The controller reads the module pose, destination and obstacles from `scanEnvironment()` / `getObjectPose()`. It plans every transit with `solveIK` + swept `checkCollision` before calling `moveJoints`. It first tries cheap, cost-ranked route templates in cylindrical coordinates around the base: a direct joint move, lift → direct at height *h*, and lift → arc at radius *r* / height *h* → drop. It demands a 15 mm safety margin and falls back to 0 mm. Results per scenario:
- `baseline` → direct
- `obstacle_barrier` → lift to ~0.48 m over the wall
- `obstacle_pillar_shifted` → inner arc at r = 0.40 m around the column
- `obstacle_inner_block` → a lifted transfer that passes outside the mid-guard and away from the rack

If no template is clear, a lazy A* over an (r, θ, z) waypoint lattice runs, followed by greedy shortcutting. Forced on its own (`context.planner = 'lattice'`), that fallback also solves all five public scenarios and my custom one.

## 2. Physical Limits & Swept Collisions

The rule that mattered most was **swept collision including the carried box**, together with the fact that a *failed* move still counts as a collision or violation. The box hangs ~40 mm below the TCP and rotates with the tool. So clearing the 0.42 m barrier needs TCP z ≈ 0.48 m, not 0.42. Because the engine runs the same swept check at execution as `checkCollision` does at planning time, verifying every segment first means no move is ever rejected at run time. I also keep tool yaw *relative to the base azimuth* constant during transit, so arcs around the base only rotate J1. The grasp yaw is the module yaw reduced by its 90° symmetry, which avoids large J6 spins.

## 3. Fault & Uncertainty Recovery

**Slip:** After `closeGripper()` I always confirm `inspectGripper().holdingObjectId === 'EM-01'`. On `GRIPPER_SLIP_FAULT` (or any failed grasp) the controller calls `openGripper()`, backs off to the hover pose, re-reads the object pose and retries, up to 4 attempts. In `soak_test_fault`, attempt 1 slips and attempt 2 succeeds.

**Noise:** The ±10 mm error is well inside the 32 mm grasp radius, so grasping at the measured pose always succeeds. But the module then sits offset in the jaws. Once the module is held, `getObjectPose` returns its true, noise-free position. So I measure the real object-to-TCP offset, rotate it by the tool's yaw change, and subtract it from the place target. That removes the bias: placement error is 0.0 mm across seeds 1–20.

## 4. Custom Scenario & Verification

`candidate/experiments/custombaffle.json` combines the following:
- a 0.95 m baffle (too tall to fly over) from x = 0.46 to 0.80 m
- a 0.26 m rack in the inner corridor
- rotated and shifted stations
- a module rotated 0.7 rad
- ±10 mm noise and a first-attempt slip

It passes with `npm run sim -- --scenario candidate/experiments/custombaffle.json --seed 42`.

**Layouts that could still break it:**
- A fully enclosed station: a lid or roof over Station A. Every route is top-down, so there is no sideways grasp.
- A corridor narrower than the lattice spacing (5 cm radial, 6 cm vertical).
- Any layout that needs the arm to change IK branch mid-transit.

**Verified myself:** My first custom layout failed with "no path". I traced it and found the home TCP `[0.38, 0, 0.60]` was *inside* my baffle, so the scenario was invalid, not the planner. I also confirmed in the engine source that a rejected `moveJoints` increments `collisionCount`, which is why every move is pre-checked.
