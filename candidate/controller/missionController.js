/**
 * PROJECT ATLAS — Mission Controller (ATLAS-6R pick-and-place), Level 2 optimized
 *
 * Strategy overview
 * -----------------
 * 1. Sense everything dynamically: object pose, destination, obstacles (no scenario coordinates).
 * 2. Every motion is planned first with solveIK + checkCollision (swept, incl. carried box) and
 *    only executed with moveJoints when the exact same check passed. Because the simulator is
 *    deterministic, a verified plan can never produce COLLISION_DETECTED at execution time.
 * 3. The mission is two "legs": start -> grasp, and grasp -> place. Each leg ends (and the
 *    loaded leg also starts) with a vertical segment above the station, so the gripper never
 *    sweeps sideways through the module or drags it across a platform.
 * 4. Leg planning ranks candidate routes by PREDICTED SIM TIME (same trapezoidal profile and
 *    0.15 s per-command overhead as the engine), not by a joint-distance proxy:
 *      a) route templates in cylindrical coordinates around the base
 *         (vertical lift to height h -> direct / arc at radius r -> vertical drop),
 *      b) lazy A* over an (r, theta, z) lattice + greedy shortcutting,
 *    and the fastest collision-free one wins. Transit segments must clear a 15 mm safety
 *    margin (falls back to 0 mm only if no route exists with the margin).
 * 5. Grasp is verified with closeGripper() + inspectGripper(). GRIPPER_SLIP_FAULT -> openGripper()
 *    and re-close in place (the module did not move, REC-06). OBJECT_NOT_IN_RANGE -> re-sense and
 *    re-approach.
 * 6. Sensor noise: after a successful grasp the held object's pose is noise-free, so we measure
 *    the true object-in-gripper offset and compensate for it at placement (no XY bias).
 *
 * Level 1 version: see git history. Optimization notes: candidate/experiments/OPTIMIZATION_NOTES.md
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number, planner?: 'lattice' | 'templates' }} [context]
 */

const CFG = {
  speed: 1.0,             // max allowed speedScale (engine cap is 1.0, see black-box F-04)
  minLift: 0.05,          // minimum vertical lift / approach above a station (TCP above object center)
  transitMargin: 0.015,   // clearance demanded on transit segments (falls back to 0)
  releaseGap: 0.004,      // object bottom this far above the destination surface at release
  maxGraspAttempts: 4,
};

const TAU = Math.PI * 2;

function wrapPi(a) {
  let x = a;
  while (x > Math.PI) x -= TAU;
  while (x < -Math.PI) x += TAU;
  return x;
}

/** Reduce a square-object yaw to the equivalent grasp yaw closest to `ref` (90° symmetry). */
function nearestSymmetricYaw(yaw, ref) {
  const q = Math.PI / 2;
  const k = Math.round((ref - yaw) / q);
  return yaw + k * q;
}

function jointMax(a, b) {
  let m = 0;
  for (let i = 0; i < 6; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function cyl(r, theta, z) {
  return [r * Math.cos(theta), r * Math.sin(theta), z];
}

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const spec = tools.getRobotSpec();
  const log = [];
  const note = (msg) => log.push(msg);

  const objectId = env.destination.targetObjectId || env.objects[0].id;
  const dest = env.destination;

  // ---------------------------------------------------------------------------
  // Time model (mirrors the engine: per-joint trapezoid, slowest joint, + command overhead)
  // ---------------------------------------------------------------------------
  const overhead = spec.timing.moveCommandOverhead;
  function moveTime(a, b, speed = CFG.speed) {
    let t = 0;
    for (let i = 0; i < 6; i++) {
      const dq = Math.abs(b[i] - a[i]);
      if (dq < 1e-9) continue;
      const v = spec.joints[i].maxVelocity * speed;
      const acc = spec.joints[i].maxAcceleration * speed;
      const ti = dq <= (v * v) / acc ? 2 * Math.sqrt(dq / acc) : dq / v + v / acc;
      if (ti > t) t = ti;
    }
    return t + overhead;
  }
  function chainTime(chain) {
    let t = 0;
    for (let i = 1; i < chain.length; i++) t += moveTime(chain[i - 1], chain[i]);
    return t;
  }

  // ---------------------------------------------------------------------------
  // Planning primitives (no motion, no sim-clock cost)
  // ---------------------------------------------------------------------------

  /** IK for a top-down pose; picks the valid solution closest to `seed`. */
  function ik(position, yaw, seed) {
    const res = tools.solveIK({ position, yaw }, { seedJoints: seed });
    return res.ok ? res.data.joints : null;
  }

  const segCache = new Map();
  function segmentClear(from, to, margin = 0) {
    const key = `${margin}|${from.map((v) => v.toFixed(6)).join(',')}|${to.map((v) => v.toFixed(6)).join(',')}`;
    if (segCache.has(key)) return segCache.get(key);
    const res = tools.checkCollision({ fromJoints: from, toJoints: to }, { safetyMargin: margin });
    const ok = res.ok && !res.data.colliding;
    segCache.set(key, ok);
    return ok;
  }

  function configClear(q, margin = 0) {
    const res = tools.checkCollision(q, { safetyMargin: margin });
    return res.ok && !res.data.colliding;
  }

  /**
   * Check a chain. Segments touching a station endpoint (vertical lift / approach) are checked at
   * margin 0 because the module legitimately rests within millimetres of the platform there.
   */
  function chainClear(chain, margin, stationStart, stationEnd) {
    for (let i = 1; i < chain.length; i++) {
      const touchesStation = (stationStart && i === 1) || (stationEnd && i === chain.length - 1);
      if (!segmentClear(chain[i - 1], chain[i], touchesStation ? 0 : margin)) return false;
    }
    return true;
  }

  /** Execute a verified joint move. Re-verifies with margin 0 (identical to the engine check). */
  function exec(q, label) {
    const cur = tools.getJointPositions().data;
    if (jointMax(cur, q) < 1e-9) return true;
    if (!segmentClear(cur, q, 0)) {
      note(`ABORT ${label}: segment not clear`);
      return false;
    }
    const res = tools.moveJoints(q, { speedScale: CFG.speed });
    if (!res.ok) {
      note(`FAIL ${label}: ${res.code} ${res.message}`);
      return false;
    }
    return true;
  }

  function execChain(chain, label) {
    for (let i = 1; i < chain.length; i++) {
      if (!exec(chain[i], `${label}#${i}`)) return false;
    }
    return true;
  }

  function dedupe(chain) {
    const out = [chain[0]];
    for (let i = 1; i < chain.length; i++) {
      if (jointMax(out[out.length - 1], chain[i]) > 1e-6) out.push(chain[i]);
    }
    return out;
  }

  /**
   * Plan one leg from (qA at pA, yaw yawA) to (qB at pB, yaw yawB).
   * stationA / stationB: endpoint is a grasp/place pose -> require a vertical segment there.
   * relYaw: tool yaw minus base azimuth, kept constant on transit waypoints.
   */
  function planLeg({ qA, pA, yawA, stationA, qB, pB, yawB, stationB, relYaw, label }) {
    const tA = Math.atan2(pA[1], pA[0]);
    const tB = Math.atan2(pB[1], pB[0]);
    const zLow = Math.max(stationA ? pA[2] : 0, stationB ? pB[2] : 0) + CFG.minLift;

    const upA = (h) => ik([pA[0], pA[1], h], yawA, qA);
    const upB = (h) => ik([pB[0], pB[1], h], yawB, qB);
    const via = (r, t, h, seed) => ik(cyl(r, t, h), wrapPi(t + relYaw), seed);

    // ---- a) templates -------------------------------------------------------
    const heights = [];
    for (let h = zLow; h <= 0.95 + 1e-9; h += 0.03) heights.push(Number(h.toFixed(3)));
    const radii = [];
    for (let r = 0.26; r <= 0.80 + 1e-9; r += 0.03) radii.push(Number(r.toFixed(3)));

    const candidates = [];
    const addCandidate = (name, mids) => {
      if (mids.some((q) => !q)) return;
      const chain = dedupe([qA, ...mids, qB]);
      candidates.push({ name, chain, time: chainTime(chain) });
    };
    if (!stationA && !stationB) addCandidate('direct', []);
    for (const h of heights) {
      const a = stationA ? upA(h) : null;
      const b = stationB ? upB(h) : null;
      if ((stationA && !a) || (stationB && !b)) continue;
      const head = stationA ? [a] : [];
      const tail = stationB ? [b] : [];
      addCandidate(`lift h=${h}`, [...head, ...tail]);
      for (const r of radii) {
        const v1 = via(r, tA, h, head[0] || qA);
        const v2 = v1 && via(r, tB, h, v1);
        addCandidate(`arc r=${r} h=${h}`, [...head, v1, v2, ...tail]);
      }
    }
    candidates.sort((x, y) => x.time - y.time || (x.name < y.name ? -1 : 1));

    const margins = [CFG.transitMargin, 0];
    for (const margin of margins) {
      let best = null;
      if (context.planner !== 'lattice') {
        for (const c of candidates) {
          if (chainClear(c.chain, margin, stationA, stationB)) {
            best = c;
            break;
          }
        }
      }
      if (context.planner !== 'templates') {
        // ---- b) lattice A* between the lowest lift points, then shortcut ----
        const sA = stationA ? upA(zLow) : qA;
        const sB = stationB ? upB(zLow) : qB;
        if (sA && sB && (!stationA || segmentClear(qA, sA, 0)) && (!stationB || segmentClear(sB, qB, 0))) {
          const pSA = stationA ? [pA[0], pA[1], zLow] : pA;
          const pSB = stationB ? [pB[0], pB[1], zLow] : pB;
          const mid = planLattice(sA, pSA, sB, pSB, relYaw, margin);
          if (mid) {
            const chain = dedupe([...(stationA ? [qA] : []), ...mid, ...(stationB ? [qB] : [])]);
            const time = chainTime(chain);
            if (!best || time < best.time - 1e-9) best = { name: `lattice (${mid.length - 2} via)`, chain, time };
          }
        }
      }
      if (best) {
        note(`${label}: ${best.name}, margin=${margin}, predicted ${best.time.toFixed(3)} s`);
        return best.chain;
      }
    }
    note(`${label}: NO PATH FOUND`);
    return null;
  }

  /** Lazy A* over a cylindrical waypoint lattice, then greedy shortcutting (keeps endpoints). */
  function planLattice(qStart, pStart, qGoal, pGoal, relYaw, margin) {
    const tS = Math.atan2(pStart[1], pStart[0]);
    const tG = Math.atan2(pGoal[1], pGoal[0]);
    const dT = wrapPi(tG - tS);
    const nT = Math.max(4, Math.ceil(Math.abs(dT) / 0.12));
    const thetas = [];
    const pad = 3;
    for (let i = -pad; i <= nT + pad; i++) thetas.push(tS + (dT * i) / nT);
    const radii = [];
    for (let r = 0.24; r <= 0.80; r += 0.05) radii.push(r);
    const zs = [];
    for (let z = 0.12; z <= 1.0; z += 0.06) zs.push(z);

    const key = (i, j, k) => `${i},${j},${k}`;
    const nodeCache = new Map();
    const canonicalSeed = (theta) => [theta, 0, 0, 0, Math.PI / 2, wrapPi(relYaw)];
    function nodeQ(i, j, k) {
      const kk = key(i, j, k);
      if (nodeCache.has(kk)) return nodeCache.get(kk);
      const theta = thetas[j];
      const q = ik(cyl(radii[i], theta, zs[k]), wrapPi(theta + relYaw), canonicalSeed(theta));
      const val = q && configClear(q, margin) ? q : null;
      nodeCache.set(kk, val);
      return val;
    }
    const pos = (i, j, k) => cyl(radii[i], thetas[j], zs[k]);
    const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

    function nearNodes(p) {
      const out = [];
      for (let i = 0; i < radii.length; i++) {
        for (let j = 0; j < thetas.length; j++) {
          for (let k = 0; k < zs.length; k++) {
            const d = dist3(pos(i, j, k), p);
            if (d < 0.12) out.push({ i, j, k, d });
          }
        }
      }
      out.sort((a, b) => a.d - b.d);
      return out.slice(0, 12);
    }

    const goalLinks = new Set();
    for (const n of nearNodes(pGoal)) {
      const q = nodeQ(n.i, n.j, n.k);
      if (q && segmentClear(q, qGoal, margin)) goalLinks.add(key(n.i, n.j, n.k));
    }
    const directOk = segmentClear(qStart, qGoal, margin);
    if (goalLinks.size === 0 && !directOk) return null;
    if (directOk) return [qStart, qGoal];

    const open = [];
    const gScore = new Map();
    const parent = new Map();
    const closed = new Set();
    const START = 'S';
    const GOAL = 'G';
    gScore.set(START, 0);
    open.push({ id: START, f: dist3(pStart, pGoal) });
    const idxOf = (id) => id.split(',').map(Number);
    let expansions = 0;

    while (open.length && expansions < 4000) {
      open.sort((a, b) => a.f - b.f || (a.id < b.id ? -1 : 1));
      const cur = open.shift();
      if (closed.has(cur.id)) continue;
      if (cur.id === GOAL) break;
      closed.add(cur.id);
      expansions++;

      const gCur = gScore.get(cur.id);
      let neighbors = [];
      let qCur;
      let pCur;
      if (cur.id === START) {
        qCur = qStart;
        pCur = pStart;
        neighbors = nearNodes(pStart).map((n) => ({ id: key(n.i, n.j, n.k), idx: [n.i, n.j, n.k] }));
      } else {
        const [i, j, k] = idxOf(cur.id);
        qCur = nodeQ(i, j, k);
        pCur = pos(i, j, k);
        for (let di = -1; di <= 1; di++) {
          for (let dj = -1; dj <= 1; dj++) {
            for (let dk = -1; dk <= 1; dk++) {
              if (!di && !dj && !dk) continue;
              const ni = i + di, nj = j + dj, nk = k + dk;
              if (ni < 0 || nj < 0 || nk < 0 || ni >= radii.length || nj >= thetas.length || nk >= zs.length) continue;
              neighbors.push({ id: key(ni, nj, nk), idx: [ni, nj, nk] });
            }
          }
        }
        if (goalLinks.has(cur.id)) neighbors.push({ id: GOAL, idx: null });
      }

      for (const nb of neighbors) {
        if (closed.has(nb.id)) continue;
        let qN;
        let pN;
        if (nb.id === GOAL) {
          qN = qGoal;
          pN = pGoal;
        } else {
          qN = nodeQ(...nb.idx);
          if (!qN) continue;
          pN = pos(...nb.idx);
        }
        const g = gCur + dist3(pCur, pN) + 0.02;
        if (g >= (gScore.get(nb.id) ?? Infinity)) continue;
        if (!segmentClear(qCur, qN, margin)) continue;
        gScore.set(nb.id, g);
        parent.set(nb.id, cur.id);
        open.push({ id: nb.id, f: g + dist3(pN, pGoal) });
      }
    }

    if (!parent.has(GOAL)) return null;
    const ids = [];
    for (let id = GOAL; id; id = parent.get(id)) ids.push(id);
    ids.reverse();
    const raw = ids.map((id) => (id === START ? qStart : id === GOAL ? qGoal : nodeQ(...idxOf(id))));

    const out = [raw[0]];
    let i = 0;
    while (i < raw.length - 1) {
      let j = raw.length - 1;
      while (j > i + 1 && !segmentClear(raw[i], raw[j], margin)) j--;
      out.push(raw[j]);
      i = j;
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Mission
  // ---------------------------------------------------------------------------

  const result = (extra = {}) => ({
    controller: 'atlas-l2-time-optimal',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    ...extra,
    log,
    missionStatus: tools.getMissionStatus().data,
  });
  const fail = (reason) => result({ aborted: reason });

  // --- Sense the object -----------------------------------------------------------
  let objPose = tools.getObjectPose(objectId).data;
  const objTheta = Math.atan2(objPose.position[1], objPose.position[0]);
  const graspYaw = nearestSymmetricYaw(objPose.yaw, objTheta);
  const relYaw = wrapPi(graspYaw - objTheta);

  /** Plan + execute: current pose -> vertical approach -> grasp pose at the sensed object. */
  function approachObject(label, fromStation) {
    objPose = tools.getObjectPose(objectId).data;
    const pGrasp = [...objPose.position];
    const qNow = tools.getJointPositions().data;
    const seed = [Math.atan2(pGrasp[1], pGrasp[0]), ...qNow.slice(1)];
    const qGrasp = ik(pGrasp, graspYaw, seed);
    if (!qGrasp) return false;
    const pNow = tools.getEndEffectorPose().data.position;
    const chain = planLeg({
      qA: qNow, pA: pNow, yawA: graspYaw, stationA: fromStation,
      qB: qGrasp, pB: pGrasp, yawB: graspYaw, stationB: true,
      relYaw, label,
    });
    return Boolean(chain && execChain(chain, label));
  }

  if (!approachObject('to-pick', false)) return fail('cannot reach grasp pose');

  // --- Grasp with fault recovery ------------------------------------------------
  let grasped = false;
  for (let attempt = 1; attempt <= CFG.maxGraspAttempts; attempt++) {
    const close = tools.closeGripper();
    const g = tools.inspectGripper().data;
    if (close.ok && g.holdingObjectId === objectId) {
      grasped = true;
      note(`grasp OK on attempt ${attempt} (quality=${g.graspQuality})`);
      break;
    }
    note(`grasp attempt ${attempt} failed: ${close.code}`);
    tools.openGripper();
    if (close.code === 'GRIPPER_SLIP_FAULT') {
      // Transient jaw slip: the module has not moved and the TCP is still inside the capture
      // envelope (REC-06), so re-close in place without extra motion.
      continue;
    }
    // Anything else (e.g. OBJECT_NOT_IN_RANGE): re-sense and re-approach from above.
    if (!approachObject(`re-approach-${attempt}`, true)) return fail('re-approach failed');
  }
  if (!grasped) return fail('grasp failed after retries');

  // --- Measure true object-in-gripper offset (held pose is noise-free) ------------
  const qGrasp = tools.getJointPositions().data;
  const pGraspTcp = tools.getEndEffectorPose().data.position;
  const heldPose = tools.getObjectPose(objectId).data;
  const offWorld = [
    heldPose.position[0] - pGraspTcp[0],
    heldPose.position[1] - pGraspTcp[1],
    heldPose.position[2] - pGraspTcp[2],
  ];
  const objH = heldPose.size[2];

  // --- Place target (compensate measured offset, rotated with the tool yaw) -------
  const dTheta = Math.atan2(dest.position[1], dest.position[0]);
  const placeYaw = wrapPi(dTheta + relYaw);
  const dYaw = placeYaw - graspYaw;
  const c = Math.cos(dYaw);
  const s = Math.sin(dYaw);
  const offRot = [c * offWorld[0] - s * offWorld[1], s * offWorld[0] + c * offWorld[1], offWorld[2]];
  const surfaceZ = dest.surfaceZ ?? dest.position[2] - objH / 2;
  const objReleaseZ = surfaceZ + objH / 2 + CFG.releaseGap;
  const pPlace = [dest.position[0] - offRot[0], dest.position[1] - offRot[1], objReleaseZ - offRot[2]];
  const qPlace = ik(pPlace, placeYaw, [dTheta, ...qGrasp.slice(1)]);
  if (!qPlace) return fail('place pose unreachable');

  const toPlace = planLeg({
    qA: qGrasp, pA: pGraspTcp, yawA: graspYaw, stationA: true,
    qB: qPlace, pB: pPlace, yawB: placeYaw, stationB: true,
    relYaw, label: 'to-place',
  });
  if (!toPlace || !execChain(toPlace, 'to-place')) return fail('transfer failed');

  const rel = tools.openGripper();
  if (!rel.ok) note(`release: ${rel.code} ${rel.message}`);

  // No retreat move: the mission is complete once the module is released (saves one command).
  return result();
}

export default runMission;
