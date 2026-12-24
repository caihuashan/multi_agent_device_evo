import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .phase1 import ROOT, build, parts, solutions
from .transfer import Transfer, TransferFailure, frame_for, trajectory
from .vision import AXIS, HEIGHT, TIP, WIDTH, locate, markers


DT = .002
NM_PER_AMP = np.array([.8, 1.2, .8, .4, .4, .4])
RESOLUTION = 2*np.pi / 2**18


@dataclass(frozen=True)
class Packet:
    angle: np.ndarray
    speed: np.ndarray
    current: np.ndarray
    touch: np.ndarray
    distance: float | None
    rgb: np.ndarray | None


def configure(scene):
    markers(scene)
    sensors = scene.find('sensor')
    for index in range(6):
        ET.SubElement(sensors, 'jointvel', joint=f'axis_{index}')
    for drive in scene.findall('actuator/motor'):
        if drive.get('name').startswith('axis_'):
            ET.SubElement(sensors, 'actuatorfrc', actuator=drive.get('name'))


class Sensors:
    def __init__(self, renderer, seed):
        self.renderer = renderer
        self.random = np.random.default_rng(seed)
        self.options = mj.MjvOption()
        self.options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.touch = np.zeros(2)
        self.distance = None
        self.pending = {}

    def read(self, data, tick, capture=False):
        raw = data.sensordata
        noise = self.random.normal
        angle = np.round((raw[:6] + noise(0, 1e-5, 6))/RESOLUTION)*RESOLUTION
        speed = raw[9:15] + noise(0, .0004, 6)
        current = np.clip(raw[15:21]/NM_PER_AMP + noise(0, .015, 6), -30, 30).round(2)
        if tick % 50 == 0:
            touch = np.clip(raw[6:8] + noise(0, .08, 2), 0, 14.71)
            self.pending['touch'] = tick+10, np.where(touch < .294, 0, touch.round(2))
        if tick == 0 or tick*30//500 != (tick-1)*30//500:
            distance = round(float(raw[8] + noise(0, .003)), 3)
            self.pending['distance'] = tick+10, distance if .04 <= raw[8] <= 4 else None
        if capture and tick % 20 == 0:
            self.renderer.update_scene(data, camera='inspection', scene_option=self.options)
            image = self.renderer.render()
            image = np.clip(image + noise(0, 2, image.shape), 0, 255).astype('uint8')
            self.pending['rgb'] = tick+20, image
        self.rgb = None
        for key, (due, value) in list(self.pending.items()):
            if tick == due:
                setattr(self, key, value)
                del self.pending[key]
        return Packet(angle, speed, current, self.touch, self.distance, self.rgb)


class Controller:
    turret_height = .13
    positive_elbow = (0,)
    extraction = {5: .102}
    traverse_time = 2.

    def __init__(self, design, source):
        self.design, self.source = design, source
        scene = ET.fromstring('<mujoco><asset><material name="steel"/><material name="black"/>'
                              '<material name="aluminum"/></asset><worldbody/></mujoco>')
        build(scene, design, parts(design)[0], self.turret_height)
        self.configure_arm(scene)
        self.arm = mj.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))
        self.estimate = mj.MjData(self.arm)
        angle = np.radians([0, 60, -60, -120, 120, 180][source])
        self.axis = np.array([np.sin(angle), 0., np.cos(angle)])
        self.start = [0, -.073, .70] + .1485*self.axis
        self.grasp = frame_for(self.axis, np.array([0., 1., 0.]))
        self.approach = self.start - .10*self.grasp[:, 0]
        self.ref = self.ik(self.approach, self.grasp)
        self.stages = []
        self.overload = 0

    def configure_arm(self, scene):
        pass

    def ik(self, point, frame):
        for joints in solutions(self.design, point, frame, self.turret_height):
            if (joints[2] > 0) == (self.source in self.positive_elbow):
                return joints
        raise TransferFailure(f'IK unavailable at {point.round(4)}')

    def move(self, name, duration, goal, force, linear=None, inspect=False):
        path, speed, acceleration = trajectory(self.ref, goal, duration, DT, linear)
        steps = len(path)-1
        estimate = self.estimate
        acc, inertia = np.zeros(8), np.zeros(8)
        frame = None
        for index in range(steps):
            obs = self.obs
            estimate.qpos[:6] = obs.angle + DT*obs.speed
            estimate.qvel[:6] = obs.speed
            estimate.qpos[6:] = .0095 if min(obs.touch) > 1 else 0
            mj.mj_fwdPosition(self.arm, estimate)
            mj.mj_fwdVelocity(self.arm, estimate)
            acc[:6] = acceleration[index] + 140*(speed[index]-obs.speed) + 4900*(path[index]-estimate.qpos[:6])
            mj.mj_mulM(self.arm, estimate, inertia, acc)
            torque = (inertia + estimate.qfrc_bias - estimate.qfrc_passive)[:6]
            loaded = np.any(abs(obs.current*NM_PER_AMP) >= .995*self.arm.actuator_ctrlrange[:6, 1])
            self.overload = self.overload+1 if loaded else 0
            if self.overload > 50:
                raise TransferFailure(f'{name}: sustained rated torque')
            if force > 0 and name != 'grasp' and min(obs.touch) < 1:
                raise TransferFailure(f'{name}: grip lost')
            grip = 1+(force-1)*np.clip((index*DT-.12)/.15, 0, 1) if name == 'grasp' else force
            self.obs = yield name, np.append(torque, grip), inspect and 20 <= steps-index-1 < 40
            if self.obs.rgb is not None:
                frame = self.obs.rgb
        self.ref = path[-1]
        self.stages.append(dict(stage=name, touch_n=self.obs.touch.tolist(), tof_m=self.obs.distance,
                                current_a=self.obs.current.tolist()))
        if np.linalg.norm(self.obs.angle-self.ref) > .04:
            raise TransferFailure(f'{name}: tracking error')
        if force > 0 and min(self.obs.touch) < 1:
            raise TransferFailure(f'{name}: grip not confirmed')
        if inspect and frame is None:
            raise TransferFailure(f'{name}: missing RGB frame')
        return frame

    def line(self, name, duration, origin, delta, frame, force):
        yield from self.move(name, duration, None, force, lambda blend: self.ik(origin + blend*delta, frame))

    def inspect(self, name, expected, force, duration=.16, peg=False):
        rgb = yield from self.move(name, duration, self.ref, force, inspect=True)
        center, axis = locate(rgb, expected, peg)
        self.stages[-1].update(rgb_center_m=center.tolist(), rgb_axis=axis.tolist())
        return center, axis

    def deploy(self):
        return ()

    def transport(self):
        return ()

    def run(self, initial):
        self.obs = initial
        yield from self.deploy()
        tip, normal = yield from self.inspect('settle', TIP, 0, .3, True)
        if normal @ AXIS < .999 or np.linalg.norm(tip-TIP) > .003:
            raise TransferFailure('fixture calibration mismatch')
        if self.obs.distance is None or abs(self.obs.distance-.115) > .015:
            raise TransferFailure(f'pregrasp range invalid: {self.obs.distance}')
        yield from self.line('approach', .9, self.approach, self.start-self.approach, self.grasp, 0)
        yield from self.move('grasp', .35, self.ref, 22)
        delta = self.extraction.get(self.source, .15)*self.axis
        yield from self.line('extract', 1.6, self.start, delta, self.grasp, 22)
        yield from self.line('escape', 1.8, self.start+delta, -.28*self.grasp[:, 0], self.grasp, 22)
        if self.source in (2, 3, 5):
            yield from self.move('traverse', self.traverse_time, self.ik(np.array([.10, -.34, .74]), self.grasp), 22)
        vertical = frame_for(np.array([0., 0., 1.]), np.array([0., 1., 0.]))
        yield from self.move('lift', 3., self.ik(np.array([.42, -.37, .83]), vertical), 22)
        yield from self.transport()
        frame = frame_for(AXIS, np.array([.50, -.28, -.82]))
        seat = TIP + .35*(tip-TIP) - .0275*AXIS
        clear = seat + .15*AXIS
        yield from self.move('carry', 2.6, self.ik(clear, frame), 22)
        center, axis = yield from self.inspect('measure', clear, 22)
        frame = Rotation.from_rotvec(np.cross(axis, AXIS)).as_matrix() @ frame
        corrected = clear + (clear-center)
        yield from self.move('align', .45, self.ik(corrected, frame), 22)
        center, axis = yield from self.inspect('aligned', clear, 22)
        if np.linalg.norm(np.cross(center-.075*axis-seat, AXIS)) > .002 or axis @ AXIS < .9998:
            raise TransferFailure('RGB alignment failed')
        yield from self.line('insert', 1.8, corrected, seat-clear, frame, 22)
        center, axis = yield from self.inspect('seated', seat, 22)
        if np.linalg.norm(center-seat) > .005 or axis @ AXIS < .999:
            raise TransferFailure('RGB seating failed')
        yield from self.move('release', .35, self.ref, -3)
        if max(self.obs.touch) > 0:
            raise TransferFailure('release not confirmed')
        yield from self.line('retreat', 1., corrected+seat-clear, -.10*frame[:, 0], frame, -2)
        center, axis = yield from self.inspect('verify', seat, 0, 1.)
        if np.linalg.norm(center-seat) > .005 or axis @ AXIS < .999 or max(self.obs.touch) > 0:
            raise TransferFailure('RGB or pressure verification failed')


def score(task, phase, grip):
    if phase != task.phase:
        if phase == 'escape':
            task.allowed.discard(task.fixture_ids[0])
            mouth = task.data.site_xpos[task.rack.mouths[task.source]]
            task.check((mouth-task.rack.tips[task.source]) @ task.rack.axes[task.source] > 0, 'shaft not clear')
        if phase == 'insert':
            task.allowed.add(task.fixture_ids[1])
        if phase == 'retreat':
            task.allowed = {task.fixture_ids[1]}
            task.check(max(task.data.qpos[-2:]) < .001, 'fingers not open')
        task.phase = phase
    task.monitor(grip > 0 and phase != 'grasp')
    attached = task.rack.attachments()
    task.check(np.array_equal(attached[task.other], task.expected[task.other]), 'other attachment changed')
    if phase in ('low', 'deploy', 'settle', 'approach', 'grasp'):
        task.check(attached[task.source, task.source], 'premature detachment')
    elif phase in ('seated', 'release'):
        task.check(np.array_equal(attached, task.expected), 'not seated')
    elif phase not in ('extract', 'insert', 'verify', 'retreat'):
        task.check(not attached[task.source].any(), 'not free')


def trial(design, source, seed, video=None):
    if design['sensors'].get('vl53l1x') != 1:
        raise ValueError('Requires one ToF sensor')
    task = Transfer(design, source, record=bool(video), configure=configure)
    error = task.drive_error()
    if error:
        return dict(source=source, seed=seed, success=False, controller_error=None,
                    scoring_error=error, duration_s=0., stages=[])
    controller = Controller(design, source)
    task.q[:] = controller.ref
    mj.mj_forward(task.model, task.data)
    task.allowed.add(task.fixture_ids[0])
    failure = scoring_error = None
    tick = 0
    with mj.Renderer(task.model, height=HEIGHT, width=WIDTH) as renderer:
        sensors = Sensors(renderer, seed)
        program = controller.run(sensors.read(task.data, tick))
        packet = None
        try:
            while True:
                phase, command, capture = program.send(packet)
                task.data.ctrl[:] = command
                task.rack.step()
                tick += 1
                packet = sensors.read(task.data, tick, capture)
                if scoring_error is None:
                    try:
                        score(task, phase, command[6])
                    except TransferFailure as error:
                        scoring_error = str(error)
        except StopIteration:
            pass
        except TransferFailure as error:
            failure = str(error)
    speed = np.linalg.norm(task.data.joint(f'energy_{source}').qvel[:3])
    separation = np.linalg.norm(task.unit.xpos-task.tcp.xpos)
    if speed >= .005 or separation <= .09 or not np.array_equal(task.rack.attachments(), task.expected):
        scoring_error = scoring_error or 'final attachment, separation or speed failed'
    if video and task.trace:
        task.video(video)
    return dict(source=source, seed=seed, success=not (failure or scoring_error), controller_error=failure,
                scoring_error=scoring_error, duration_s=tick*DT, stages=controller.stages,
                final_speed_m_s=float(speed), separation_m=float(separation),
                attachments=task.rack.attachments().astype(int).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--source', type=int, choices=range(6), default=1)
    group.add_argument('--all', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    if args.all and args.video:
        parser.error('Choose a single source for video')
    design = json.loads((ROOT/'design.json').read_text())
    results = []
    for source in range(6) if args.all else [args.source]:
        result = trial(design, source, args.seed+source, args.video)
        results.append(result)
        print(source, result['controller_error'] or 'OK', result['scoring_error'] or 'OK', result['duration_s'], flush=True)
    if args.report:
        args.report.write_text(json.dumps(dict(design=design, trials=results), indent=2))
    if not all(result['success'] for result in results):
        raise SystemExit(1)
