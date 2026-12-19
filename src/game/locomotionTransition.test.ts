import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeCharacterJogPoseInPlace,
  computeCharacterLocomotionPoseInPlace,
  computeCharacterRunCyclePoseInPlace,
  computeCharacterWalkPoseInPlace,
  computeLocomotionGaitInPlace,
  createCharacterRunPoseScratch,
  createLocomotionGaitScratch,
} from './characterRunPose';
import {
  createPaceHoldTransitionState,
  PACE_HOLD_TO_RUN_SEC,
  resetPaceHoldTransitionState,
  stepPaceHoldTransition,
} from './locomotionTransition';
import {
  PLAYER_NPC_WALK_SPEED_MPS,
  PLAYER_SPRINT_SPEED_MPS,
  stepPlayerOnFoot,
} from './physics';
import { CALDAS_URBAN_BOUNDS } from './geo';
import { createInitialPlayer } from './worldInit';
import type { InputSnapshot } from './types';

function makeMoveInput(overrides: Partial<InputSnapshot> = {}): InputSnapshot {
  return {
    up: true,
    down: false,
    left: false,
    right: false,
    analogMoveX: 0,
    analogMoveY: 0,
    sprintOrBrake: false,
    sprint: false,
    sprintRamp01: 0,
    fastWalk: false,
    interactJustPressed: false,
    honkJustPressed: false,
    missionJustPressed: false,
    ...overrides,
  };
}

test('short tap toggles brisk walk without triggering sprint commit and relaxes smoothly', () => {
  const st = createPaceHoldTransitionState();
  const dt = 1 / 60;

  // Hold for 0.12s (< PACE_HOLD_TO_RUN_SEC)
  for (let i = 0; i < 7; i++) {
    stepPaceHoldTransition(st, {
      dt,
      paceBtnHeld: true,
      l3SprintHeld: false,
      hasMoveInput: true,
      inVehicle: false,
      suppressed: false,
    });
  }
  assert.equal(st.sprintEngaged, false, 'short tap must not commit sprint');
  assert.ok(st.anticipation01 > 0.05, `expected subtle anticipation during hold, got ${st.anticipation01}`);
  assert.ok(st.paceRamp01 < 0.28, `pre-commit ramp must stay gentle, got ${st.paceRamp01}`);

  // Release button -> toggles fastWalkLatched on
  stepPaceHoldTransition(st, {
    dt,
    paceBtnHeld: false,
    l3SprintHeld: false,
    hasMoveInput: true,
    inVehicle: false,
    suppressed: false,
  });
  assert.equal(st.fastWalkLatched, true);
  assert.equal(st.fastWalkActive, true);
  assert.equal(st.sprintEngaged, false);

  // Relax back down smoothly
  for (let i = 0; i < 60; i++) {
    stepPaceHoldTransition(st, {
      dt,
      paceBtnHeld: false,
      l3SprintHeld: false,
      hasMoveInput: true,
      inVehicle: false,
      suppressed: false,
    });
  }
  assert.equal(st.paceRamp01, 0);
  assert.ok(st.anticipation01 < 0.002, `expected anticipation settled, got ${st.anticipation01}`);
  assert.ok(st.drive01 < 0.002, `expected drive settled, got ${st.drive01}`);
});

test('holding pace button produces continuous walk -> anticipation -> jog -> sprint -> rundown transition without spikes', () => {
  const st = createPaceHoldTransitionState();
  const player = createInitialPlayer();
  const gait = createLocomotionGaitScratch();
  const pose = createCharacterRunPoseScratch();
  const prevPose = createCharacterRunPoseScratch();
  const dt = 1 / 60;

  // Establish steady walking speed
  for (let i = 0; i < 60; i++) {
    stepPaceHoldTransition(st, {
      dt,
      paceBtnHeld: false,
      l3SprintHeld: false,
      hasMoveInput: true,
      inVehicle: false,
      suppressed: false,
      currentSpeed: player.speed,
    });
    stepPlayerOnFoot(
      player,
      makeMoveInput({
        sprint: st.sprintEngaged,
        sprintRamp01: st.paceRamp01,
        fastWalk: st.fastWalkActive,
      }),
      dt,
      CALDAS_URBAN_BOUNDS,
      0
    );
  }
  assert.ok(
    Math.abs(player.speed - PLAYER_NPC_WALK_SPEED_MPS) < 0.12,
    `expected steady walk ~${PLAYER_NPC_WALK_SPEED_MPS}, got ${player.speed}`
  );

  let maxSpeedJump = 0;
  let maxTransitionKneeDelta = 0;
  let maxKneeDelta = 0;
  let maxElbowDelta = 0;
  let sawPreCommitAnticipation = false;
  let sawJogStage = false;
  let prevSpeed = player.speed;
  let prevRamp = st.paceRamp01;
  let maxRampStepAtCommit = 0;

  computeLocomotionGaitInPlace(player.speed, gait);
  computeCharacterLocomotionPoseInPlace(
    player.walkPhase,
    gait.movingRatio,
    gait.runBlend,
    { anticipation01: st.anticipation01, drive01: st.drive01 },
    prevPose
  );

  // Hold sprint button for 1.3 seconds
  for (let i = 0; i < 78; i++) {
    const t = (i + 1) * dt;
    const wasEngaged = st.sprintEngaged;
    stepPaceHoldTransition(st, {
      dt,
      paceBtnHeld: true,
      l3SprintHeld: false,
      hasMoveInput: true,
      inVehicle: false,
      suppressed: false,
      currentSpeed: player.speed,
    });
    if (!wasEngaged && st.sprintEngaged) {
      maxRampStepAtCommit = st.paceRamp01 - prevRamp;
    }
    if (t < PACE_HOLD_TO_RUN_SEC && st.anticipation01 > 0.1) {
      sawPreCommitAnticipation = true;
    }

    stepPlayerOnFoot(
      player,
      makeMoveInput({
        sprint: st.sprintEngaged,
        sprintOrBrake: st.sprintEngaged,
        sprintRamp01: st.paceRamp01,
        fastWalk: st.fastWalkActive,
      }),
      dt,
      CALDAS_URBAN_BOUNDS,
      0
    );

    computeLocomotionGaitInPlace(player.speed, gait);
    computeCharacterLocomotionPoseInPlace(
      player.walkPhase,
      gait.movingRatio,
      gait.runBlend,
      { anticipation01: st.anticipation01, drive01: st.drive01 },
      pose
    );

    if (gait.runBlend > 0.2 && gait.runBlend < 0.75) {
      sawJogStage = true;
    }

    const dSpeed = Math.abs(player.speed - prevSpeed);
    if (dSpeed > maxSpeedJump) maxSpeedJump = dSpeed;
    const dKnee = Math.abs(pose.kneeRRotZ - prevPose.kneeRRotZ);
    const dElbow = Math.abs(pose.elbowRRotZ - prevPose.elbowRRotZ);
    if (gait.runBlend < 0.98 && dKnee > maxTransitionKneeDelta) {
      maxTransitionKneeDelta = dKnee;
    }
    if (dKnee > maxKneeDelta) maxKneeDelta = dKnee;
    if (dElbow > maxElbowDelta) maxElbowDelta = dElbow;

    prevSpeed = player.speed;
    prevRamp = st.paceRamp01;
    Object.assign(prevPose, pose);
  }

  assert.equal(sawPreCommitAnticipation, true, 'expected push-off anticipation during hold window before commit');
  assert.equal(sawJogStage, true, 'expected smooth progression through intermediate jog blend');
  assert.ok(maxRampStepAtCommit < 0.05, `ramp must be continuous across commit boundary, got ${maxRampStepAtCommit}`);
  assert.ok(
    maxSpeedJump / dt <= 11.5,
    `acceleration must stay physically bounded (<= 11.5 m/s^2), got ${maxSpeedJump / dt}`
  );
  assert.ok(
    maxTransitionKneeDelta < 0.35,
    `transition knee motion must remain smooth frame-to-frame, got ${maxTransitionKneeDelta}`
  );
  assert.ok(
    maxKneeDelta < 0.58,
    `full-cycle knee motion must stay free of singular snaps, got ${maxKneeDelta}`
  );
  assert.ok(maxElbowDelta < 0.30, `elbow motion must remain smooth frame-to-frame, got ${maxElbowDelta}`);
  assert.ok(
    player.speed > PLAYER_SPRINT_SPEED_MPS - 0.5,
    `expected full sprint speed after 1.3s hold, got ${player.speed}`
  );

  // Release button while keeping forward movement -> smooth rundown back to walk
  let rundownMidSpeed = false;
  for (let i = 0; i < 60; i++) {
    stepPaceHoldTransition(st, {
      dt,
      paceBtnHeld: false,
      l3SprintHeld: false,
      hasMoveInput: true,
      inVehicle: false,
      suppressed: false,
      currentSpeed: player.speed,
    });
    stepPlayerOnFoot(
      player,
      makeMoveInput({
        sprint: st.sprintEngaged,
        sprintRamp01: st.paceRamp01,
        fastWalk: st.fastWalkActive,
      }),
      dt,
      CALDAS_URBAN_BOUNDS,
      0
    );
    if (i === 12 && player.speed > 3.0 && player.speed < 6.8) {
      rundownMidSpeed = true;
    }
  }
  assert.equal(rundownMidSpeed, true, 'releasing sprint while walking should smoothly run down through jog speed');
  assert.ok(player.speed < PLAYER_NPC_WALK_SPEED_MPS + 0.5, `expected rundown back to walk, got ${player.speed}`);
});

test('jog pose bridges walk and run biomechanics smoothly with symmetry and reset safety', () => {
  const w = createCharacterRunPoseScratch();
  const j = createCharacterRunPoseScratch();
  const r = createCharacterRunPoseScratch();

  computeCharacterWalkPoseInPlace(Math.PI / 2, 1.0, w);
  computeCharacterJogPoseInPlace(Math.PI / 2, 1.0, j);
  computeCharacterRunCyclePoseInPlace(Math.PI / 2, 1.0, r);

  // Jog sits smoothly between walk and run across key biomechanical metrics
  assert.ok(Math.abs(j.kneeRRotZ) > Math.abs(w.kneeRRotZ) && Math.abs(j.kneeRRotZ) < Math.abs(r.kneeRRotZ));
  assert.ok(j.elbowRRotZ > w.elbowRRotZ && j.elbowRRotZ < r.elbowRRotZ);
  assert.ok(j.bodyPosY > w.bodyPosY && j.bodyPosY < r.bodyPosY);
  assert.ok(j.bodyRotZ < w.bodyRotZ && j.bodyRotZ > r.bodyRotZ);
  assert.ok(Math.abs(j.kneeRRotX) <= 0.025);

  // Opposite phase symmetry
  const jOpp = createCharacterRunPoseScratch();
  computeCharacterJogPoseInPlace((3 * Math.PI) / 2, 1.0, jOpp);
  assert.ok(Math.abs(j.legLRotZ - jOpp.legRRotZ) < 1e-6);
  assert.ok(Math.abs(j.kneeRRotZ - jOpp.kneeLRotZ) < 1e-6);
  assert.ok(Math.abs(j.elbowRRotZ - jOpp.elbowLRotZ) < 1e-6);

  // State reset clears everything cleanly
  const st = createPaceHoldTransitionState();
  st.fastWalkLatched = true;
  st.paceRamp01 = 0.8;
  st.anticipation01 = 0.5;
  st.drive01 = 0.7;
  resetPaceHoldTransitionState(st);
  assert.equal(st.fastWalkLatched, false);
  assert.equal(st.paceRamp01, 0);
  assert.equal(st.anticipation01, 0);
  assert.equal(st.drive01, 0);
});
