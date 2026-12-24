import argparse
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .phase1 import ROOT, EnergyRack, build, parts, solutions


class TransferFailure(RuntimeError):
    pass


def frame_for(axis, forward):
    forward = forward - axis * (axis @ forward)
    forward /= np.linalg.norm(forward)
    return np.column_stack([forward, np.cross(axis, forward), axis])


def trajectory(start, goal, duration, timestep, linear=None):
    fractions = np.linspace(0, 1, round(duration / timestep) + 1)
    blend = fractions**3 * (10 - 15*fractions + 6*fractions**2)
    path = (start + blend[:, None]*(goal-start) if linear is None
            else np.array([linear(value) for value in blend]))
    speed = np.gradient(path, timestep, axis=0)
    return path, speed, np.gradient(speed, timestep, axis=0)


class Transfer:
    def __init__(self, design, source, record=False, configure=None, turret_height=.13):
        self.design = design
        self.source = source
        motors, _ = parts(design)
        if design['sensors'].get('sen0297') != 2:
            raise ValueError('Dynamic transfer requires two finger pads')

        def robot(scene):
            build(scene, design, motors, turret_height)
            if configure is not None:
                configure(scene)
            scene.find('option').attrib.update(cone='elliptic', impratio='10')
            for side in ('left', 'right'):
                pad = scene.find(f".//body[@name='{side}']/geom")
                pad.attrib.update(priority='2', condim='6', friction='1.4 0.01 0.001',
                                  solref='0.004 1', solimp='0.99 0.999 0.001')

        self.rack = EnergyRack(add_robot=robot)
        self.model, self.data = self.rack.model, self.rack.data
        self.unit = self.data.body(f'energy_{source}')
        self.tcp = self.data.site('tcp')
        self.q = self.data.qpos[-8:-2]
        self.vel = self.data.qvel[-8:-2]
        self.acc = np.zeros(self.model.nv)
        self.inertia = np.zeros_like(self.acc)
        self.trace = [] if record else None
        self.phase = 'initialization'
        self.stages = []
        self.expected = np.eye(6, len(self.rack.pegs), dtype=bool)
        self.expected[source, source] = False
        self.expected[source, -1] = True
        self.other = np.arange(6) != source
        self.pads = [self.data.sensor(side) for side in ('left', 'right')]
        self.peak_torque = np.zeros(6)
        self.peak_speed = np.zeros(6)
        self.peak_touch = np.zeros(2)
        self.robot_id = self.model.body('pedestal').id
        self.allowed = {self.model.body(side).id for side in ('left', 'right')}
        self.fixture_ids = [self.model.body(name).id for name in ('resource_zone', 'assembly_zone')]
        self.contacts_lost = 0
        self.ground_contacts = set()
        self.tick = 0

    def drive_error(self):
        required = [f'axis_{index}' for index in range(6)] + ['grip']
        actual = [self.model.actuator(index).name for index in range(self.model.nu)]
        missing = [name for name in required if name not in actual]
        if missing:
            return 'Missing modeled transmission: ' + ', '.join(missing)
        if actual[:7] != required:
            return 'Unexpected arm actuator order'
        return None

    def ik(self, point, frame):
        for joints in solutions(self.design, point, frame):
            if (joints[2] > 0) == (self.source == 0):
                return joints
        raise TransferFailure(f'IK unavailable at {point.round(4)}')

    def touch(self):
        return np.array([pad.data[0] for pad in self.pads])

    def check(self, condition, message):
        if not condition:
            raise TransferFailure(f'{self.phase} at {self.data.time:.3f}s: {message}')

    def monitor(self, holding):
        pairs = self.model.geom_bodyid[self.data.contact.geom]
        relevant = (pairs >= self.robot_id).any(axis=1) | (pairs == self.unit.id).any(axis=1)
        for first, second in set(map(tuple, pairs[relevant])):
            if min(first, second) == 0 and max(first, second) in self.ground_contacts:
                continue
            partner = second if first == self.unit.id else first
            if self.unit.id not in (first, second) or partner not in self.allowed:
                raise TransferFailure(f'{self.phase}: collision between {self.model.body(first).name} '
                                      f'and {self.model.body(second).name}')
        self.peak_touch = np.maximum(self.peak_touch, self.touch())
        if holding:
            self.contacts_lost = self.contacts_lost + 1 if min(self.touch()) < 1 else 0
            self.check(self.contacts_lost < 20, 'lost finger contact')
            self.check(np.linalg.norm(self.unit.xpos - self.tcp.xpos) < .015, 'unit slipped')
        if self.phase in ('retreat', 'verify'):
            self.check(np.array_equal(self.rack.attachments(), self.expected), 'attachment changed')
            self.check(max(self.touch()) < .1, 'finger still loaded')
        self.peak_torque = np.maximum(self.peak_torque, abs(self.data.actuator_force[:6]))
        self.peak_speed = np.maximum(self.peak_speed, abs(self.vel))
        if self.trace is not None and self.tick % 20 == 0:
            self.trace.append(self.data.qpos.copy())
        self.tick += 1

    def move(self, name, duration, goal, force, linear=None):
        self.phase = name
        path, speed, acceleration = trajectory(self.ref, goal, duration, self.model.opt.timestep, linear)
        for index in range(len(path)-1):
            self.acc[-8:-2] = acceleration[index] + 140*(speed[index]-self.vel) + 4900*(path[index]-self.q)
            mj.mj_mulM(self.model, self.data, self.inertia, self.acc)
            self.data.ctrl[:6] = (self.inertia + self.data.qfrc_bias - self.data.qfrc_passive)[-8:-2]
            if name == 'grasp':
                elapsed = index * self.model.opt.timestep
                self.data.ctrl[6] = 1 + (force-1)*np.clip((elapsed-.12)/.15, 0, 1)
            else:
                self.data.ctrl[6] = force
            self.rack.step()
            self.monitor(force > 0 and name != 'grasp')
        self.ref = path[-1]
        attached = self.rack.attachments()
        self.stages.append(dict(stage=name, time_s=round(self.data.time, 3),
                                touch_n=self.touch().round(3).tolist(),
                                tcp_m=self.tcp.xpos.round(5).tolist(),
                                center_m=self.unit.xpos.round(5).tolist(),
                                attached=np.flatnonzero(attached[self.source]).tolist()))
        self.check(np.array_equal(attached[self.other], self.expected[self.other]), 'another unit moved')
        self.check(np.linalg.norm(self.q-self.ref) < .04, 'joint tracking error')
        if force > 0:
            self.check(min(self.touch()) > 1, 'two-sided grasp not confirmed')
        if name in ('settle', 'approach', 'grasp'):
            self.check(attached[self.source, self.source], 'source not seated')
        elif name in ('insert', 'release', 'retreat', 'verify'):
            self.check(np.array_equal(attached, self.expected), 'assembly not seated')
        else:
            self.check(not attached[self.source].any(), 'unit still attached')

    def line(self, name, duration, origin, delta, frame, force):
        self.move(name, duration, None, force, lambda blend: self.ik(origin + blend*delta, frame))

    def run(self):
        error = self.drive_error()
        if error:
            raise TransferFailure(error)
        source = self.source
        rack = self.rack
        axis = rack.axes[source]
        start = rack.tips[source] + axis*(0.075-rack.depth)
        grasp = frame_for(axis, np.array([0., 1., 0.]))
        approach = start - grasp[:, 0]*0.10
        self.ref = self.ik(approach, grasp)
        self.q[:] = self.ref
        mj.mj_forward(self.model, self.data)
        self.allowed.add(self.fixture_ids[0])
        self.move('settle', .3, self.ref, 0)
        self.line('approach', .9, approach, start-approach, grasp, 0)
        self.move('grasp', .35, self.ref, 22)
        distance = .102 if source == 5 else .15
        extracted = start + distance*axis
        self.line('extract', 1.6, start, axis*distance, grasp, 22)
        mouth = self.data.site_xpos[rack.mouths[source]]
        self.check((mouth - rack.tips[source]) @ axis > 0, 'bore not clear of shaft')
        self.allowed.remove(self.fixture_ids[0])
        self.line('escape', 1.8, extracted, -grasp[:, 0]*.28, grasp, 22)
        target = rack.axes[-1]
        frame = frame_for(target, np.array([.50,-.28,-.82]))
        seat = rack.tips[-1] + target*(.075-rack.depth)
        clear = seat + .15*target
        if source in (2, 3, 5):
            self.move('traverse', 2., self.ik(np.array([.10, -.34, .74]), grasp), 22)
        vertical = frame_for(np.array([0., 0., 1.]), np.array([0., 1., 0.]))
        waypoint = self.ik(np.array([.42, -.37, .83]), vertical)
        self.move('lift', 3., waypoint, 22)
        self.move('carry', 2.6, self.ik(clear, frame), 22)
        self.phase = 'align'
        rotation = Rotation.from_rotvec(np.cross(self.unit.xmat[2::3], target)).as_matrix()
        frame = rotation @ frame
        shift = clear - self.unit.xpos
        clear += shift
        seat += shift
        self.move('align', .45, self.ik(clear, frame), 22)
        mouth = self.data.site_xpos[rack.mouths[source]]
        radial = np.linalg.norm(np.cross(mouth - rack.tips[-1], target))
        self.check(radial < .0015 and self.unit.xmat[2::3] @ target > .9999, 'misaligned bore')
        self.allowed.add(self.fixture_ids[1])
        self.line('insert', 1.8, clear, seat-clear, frame, 22)
        self.move('release', .35, self.ref, -3)
        self.check(max(self.touch()) < .1 and max(self.data.qpos[-2:]) < .001, 'release failed')
        self.allowed = {self.fixture_ids[1]}
        self.line('retreat', 1., seat, -.10*frame[:, 0], frame, -2)
        self.move('verify', 1., self.ref, 0)
        self.check(np.linalg.norm(self.unit.xpos-self.tcp.xpos) > .09, 'insufficient separation')
        self.check(np.linalg.norm(self.data.joint(f'energy_{source}').qvel[:3]) < .005, 'not settled')

    def video(self, path, follow=False):
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.lookat[:] = [.40, -.17, .56]
        camera.distance, camera.azimuth, camera.elevation = 1.93, 105, -20
        if follow:
            camera.distance, camera.azimuth, camera.elevation = 2.35, 103, -17
        replay = mj.MjData(self.model)
        options = mj.MjvOption()
        options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
        command = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', '960x640', '-r', '25', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(path)]
        with mj.Renderer(self.model, height=640, width=960) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                for pose in self.trace:
                    replay.qpos[:] = pose
                    mj.mj_forward(self.model, replay)
                    if follow:
                        camera.lookat[:] = replay.body('pedestal').xpos + [0, .21, .35]
                    renderer.update_scene(replay, camera=camera, scene_option=options)
                    encoder.stdin.write(renderer.render().tobytes())
        if encoder.returncode:
            raise RuntimeError('Video encoding failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--source', type=int, choices=range(6), default=1)
    group.add_argument('--all', action='store_true')
    parser.add_argument('--design', type=Path, default=ROOT/'design.json')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    if args.video and args.all:
        parser.error('Choose a single source for video')
    design = json.loads(args.design.read_text())
    trials = []
    for source in range(6) if args.all else [args.source]:
        task = Transfer(design, source, record=bool(args.video))
        failure = None
        try:
            task.run()
        except TransferFailure as error:
            failure = str(error)
        trials.append(dict(source=source, success=failure is None, failure=failure,
                           duration_s=round(task.data.time, 3), stages=task.stages,
                           peak_nm=task.peak_torque.round(3).tolist(),
                           peak_touch_n=task.peak_touch.round(3).tolist(),
                           peak_rad_s=task.peak_speed.round(3).tolist()))
        print(source, failure or 'PASS', trials[-1]['duration_s'], 's', flush=True)
        if args.video:
            task.video(args.video)
    if args.report:
        args.report.write_text(json.dumps(dict(design=design, trials=trials), indent=2))
    if not all(trial['success'] for trial in trials):
        raise SystemExit(1)
