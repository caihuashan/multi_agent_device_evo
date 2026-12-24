import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from ..official_validator import geometry_faults, mobile_drives, preflight
from .assembly import box, fit_arm, motor
from .envelope import Inspection
from .phase1 import BASE, CATALOG, LIMITS, ROOT, parts, vector
from .sensed import Controller, DT, RESOLUTION, Sensors, configure, score
from .transfer import Transfer, TransferFailure
from .vision import HEIGHT, ORIGIN, WIDTH


CONFIG = json.loads((ROOT/'mobile.json').read_text())
DISTANCE = CONFIG['station_spacing_m'] - .98
RADIUS = CONFIG['wheel_radius_m']
MOTOR = CATALOG['motors'][CONFIG['wheel_motor']]
DRIVE_TIME = max(2., 1.875*DISTANCE/(RADIUS*MOTOR['rated_rpm']*np.pi/30*.8))
WHEELS = [f'wheel_{index}' for index in range(4)]
OFFSET = np.array(CONFIG['deck_offset_m'])


def validate_mounts(design, offset=OFFSET, wheelbase=CONFIG['wheelbase_m']):
    if CONFIG['station_spacing_m'] != 3 or offset.shape != (3,) or offset[2] != 0:
        raise ValueError('Use the fixed 3 m field and horizontal deck offsets')
    specs = [CATALOG['motors'][key]['size_mm'] for key in
             [*design['motors'], design['gripper_motor'], CONFIG['wheel_motor']]]
    if specs != [[57, 53.3], [76, 62.5], [57, 53.3]] + [[57, 46]]*5:
        raise ValueError('Redesign mounts for changed motor envelopes')
    if CONFIG['deck_size_m'][1] != .32 or CONFIG['wheel_width_m'] != .045 or CONFIG['track_m'] != .52:
        raise ValueError('Wheel mounts require the specified deck width, tire width and track')
    half = np.array(CONFIG['deck_size_m'])/2
    if np.any(abs(offset[:2])+.024 > half[:2]) or wheelbase/2+.026 > half[0]:
        raise ValueError('Arm or wheel mount outside deck')


def chassis(scene, design, offset=OFFSET, wheelbase=CONFIG['wheelbase_m']):
    configure(scene)
    world = scene.find('worldbody')
    world.find("camera[@name='inspection']").set('pos', vector(ORIGIN + [DISTANCE, 0, 0]))
    base = world.find("body[@name='pedestal']")
    base.remove(base.find('geom'))
    fit_arm(scene, design)
    add_platform(scene, base, offset, wheelbase)


def add_platform(scene, base, offset, wheelbase, deck_size=None, standard_wheels=True):
    scene.find("worldbody/body[@name='assembly_zone']").set('pos', vector([CONFIG['station_spacing_m'], 0, 0]))
    add = ET.SubElement
    add(base, 'freejoint', name='chassis')
    size = np.array(CONFIG['deck_size_m'] if deck_size is None else deck_size)
    half = size/2
    track = size[1] + CONFIG['track_m'] - CONFIG['deck_size_m'][1]
    add(base, 'geom', name='deck', type='box', size=vector(half), pos=vector(offset+[0, 0, -half[2]]),
        material='aluminum', mass=str(CONFIG['deck_mass_kg']))
    if not standard_wheels:
        return
    for index, name in enumerate(WHEELS):
        side = (-1)**index
        position = [(-1)**(index//2)*wheelbase/2, side*track/2, RADIUS-BASE[2]]
        position = offset + position
        box(base, f'mount_{name}', position-[0, side*.08925, 0], [.026, .01075, .026], .075, 'steel')
        motor(base, name, MOTOR, position-[0, side*(CONFIG['wheel_width_m']/2+.033), 0],
              [0, side, 0], [-1 if index < 2 else 1, 0, 0])
        wheel = ET.Element('body', name=name, pos=vector(position))
        base.insert(index, wheel)
        add(wheel, 'joint', name=name, axis='0 1 0', armature='.003', damping='.005')
        add(wheel, 'geom', name=f'tire_{name}', type='cylinder', zaxis='0 1 0', material='black',
            size=vector([RADIUS, CONFIG['wheel_width_m']/2]), mass=str(.18+MOTOR['mass_g']/1000),
            friction='1.2 .005 .0001', priority='2', solref='.004 1', solimp='.99 .999 .001')
        add(wheel, 'geom', name=f'hub_{name}', type='cylinder', zaxis='0 1 0', material='steel',
            pos=vector([0, side*(CONFIG['wheel_width_m']/2+.001), 0]),
            size='0.032 0.001', density='0', contype='0', conaffinity='0')
        limit = MOTOR['rated_nm']
        add(scene.find('actuator'), 'motor', name=name, joint=name, ctrlrange=f'{-limit} {limit}')
        add(scene.find('sensor'), 'jointpos', joint=name)
        add(scene.find('sensor'), 'jointvel', joint=name)


class Mobile(Controller):
    turret_height = CONFIG['turret_height_m']
    positive_elbow = ()
    extraction = {0: .115, 2: .115, 5: .102}
    traverse_time = 3.

    def configure_arm(self, scene):
        fit_arm(scene, self.design)

    def __init__(self, design, source, low_joints=CONFIG['low_joints_deg'], drive_scale=1.):
        super().__init__(design, source)
        self.ready = self.ref
        self.ref = np.radians(low_joints)
        self.drive_time = DRIVE_TIME*drive_scale
        self.elapsed = 0.

    def deployment_path(self):
        raised = self.ref.copy()
        raised[0] = self.ready[0]
        raised[1] = np.radians(85)
        return [(2., raised), (3., self.ready)]

    def deploy(self):
        yield from self.move('low', .6, self.ref, 0)
        for duration, goal in self.deployment_path():
            yield from self.move('deploy', duration, goal, 0)

    def transport(self):
        yield from self.move('drive', self.drive_time+.5, self.ref, 22)

    def wheels(self, phase, readings):
        if phase == 'drive':
            self.elapsed = min(self.elapsed+DT, self.drive_time)
        fraction = self.elapsed/self.drive_time
        angle = DISTANCE/RADIUS*fraction**3*(10-15*fraction+6*fraction**2)
        speed = DISTANCE/RADIUS*30*fraction**2*(1-fraction)**2/self.drive_time
        position, velocity = readings.T
        return 12*(angle-position-DT*velocity)+.6*(speed-velocity)


def trial(design, source, seed, video=None, *, offset=OFFSET, wheelbase=CONFIG['wheelbase_m'],
          low_joints=CONFIG['low_joints_deg'], drive_scale=1., quick_fail=False):
    validate_mounts(design, offset, wheelbase)
    if DISTANCE <= 0 or RADIUS <= 0 or design['sensors'].get('vl53l1x') != 1:
        raise ValueError('Requires positive travel and wheel radius, and one ToF sensor')
    folded = np.radians(low_joints)
    limits = LIMITS.copy()
    limits[2] = np.pi
    if folded.shape != (6,) or not np.all(abs(folded) <= limits):
        raise ValueError('Invalid low posture')
    task = Transfer(design, source, record=bool(video), configure=lambda scene: chassis(scene, design, offset, wheelbase),
                    turret_height=Mobile.turret_height)
    task.ground_contacts = {task.model.body(name).id for name in WHEELS}
    task.allowed.add(task.fixture_ids[0])
    data = task.data
    task.q[:] = folded
    mj.mj_forward(task.model, data)
    inspection = Inspection.mobile(task, offset)
    drives = mobile_drives(parts(design)[0], MOTOR)
    admission = preflight(inspection, drives)
    if admission['passed']:
        robot = Mobile(design, source, low_joints, drive_scale)
        targets = [{f'axis_{index}': angle for index, angle in enumerate(goal)}
                   for duration, goal in robot.deployment_path()]
        admission = preflight(inspection, drives, targets)
    if not admission['passed']:
        checks = admission['inspection']
        return dict(source=source, seed=seed, success=False, controller_error=None,
                    scoring_error=', '.join(admission['faults']), validation=admission,
                    duration_s=0., stages=[], inspection=checks, low_mm=checks['storage_mm'][2],
                    travel_m=[0., 0., 0.], mechanical_validation=False)
    peak_speed = peak_torque = peak_tilt = 0.
    base = data.body('pedestal')
    failure = scoring_error = None
    tick = 0
    with mj.Renderer(task.model, height=HEIGHT, width=WIDTH) as renderer:
        sensors = Sensors(renderer, seed)
        program = robot.run(sensors.read(data, tick))
        packet = None
        try:
            while True:
                phase, command, capture = program.send(packet)
                readings = data.sensordata[-8:].reshape(4, 2).copy()
                readings[:, 0] = np.round(readings[:, 0]/RESOLUTION)*RESOLUTION
                readings[:, 1] += sensors.random.normal(0, .0004, 4)
                data.ctrl[:7] = command
                data.ctrl[7:] = robot.wheels(phase, readings)
                task.rack.step()
                tick += 1
                packet = sensors.read(data, tick, capture)
                peak_speed = max(peak_speed, float(abs(data.sensordata[-7::2]).max()))
                peak_torque = max(peak_torque, float(abs(data.actuator_force[7:]).max()))
                peak_tilt = max(peak_tilt, float(np.arccos(np.clip(base.xmat[8], -1, 1))))
                inspection.sample(phase)
                if quick_fail and (phase == 'low' or inspection.interference or inspection.gap < .001):
                    status = inspection.report()
                    if not status['storage_ok'] or status['interference'] or not status['motors_ok']:
                        raise TransferFailure('geometry violation')
                if scoring_error is None:
                    try:
                        score(task, phase, command[6])
                    except TransferFailure as error:
                        scoring_error = str(error)
                        if quick_fail:
                            break
        except StopIteration:
            pass
        except TransferFailure as error:
            failure = str(error)
    mj.mj_forward(task.model, data)
    offset = base.xpos-BASE
    speed = np.linalg.norm(data.joint(f'energy_{source}').qvel[:3])
    separation = np.linalg.norm(task.unit.xpos-task.tcp.xpos)
    inspection.sample(phase if tick else 'low')
    checks = inspection.report()
    if not checks['storage_ok']:
        scoring_error = scoring_error or 'storage exceeds 600 x 600 x 250 mm'
    if not (checks['box_ok'] or checks['sphere_ok']):
        scoring_error = scoring_error or 'both extension envelopes exceeded'
    if not checks['motors_ok']:
        scoring_error = scoring_error or 'motor clearance below 1 mm'
    if checks['interference']:
        scoring_error = scoring_error or f"part interference: {checks['interference']}"
    if peak_tilt > np.radians(5):
        scoring_error = scoring_error or 'excessive chassis tilt'
    if peak_speed*30/np.pi > MOTOR['rated_rpm']:
        scoring_error = scoring_error or 'wheel speed exceeded'
    if np.linalg.norm(offset[:2]-[DISTANCE, 0]) > .01:
        scoring_error = scoring_error or 'parking error'
    if speed >= .005 or separation <= .09 or not np.array_equal(task.rack.attachments(), task.expected):
        scoring_error = scoring_error or 'final placement failed'
    if video and task.trace:
        task.video(video, follow=True)
    faults = geometry_faults(checks)
    if peak_tilt > np.radians(5) or peak_speed*30/np.pi > MOTOR['rated_rpm']:
        faults.append('chassis_limits')
    admission.update(passed=not faults, faults=faults, inspection=checks)
    return dict(source=source, seed=seed, success=not (failure or scoring_error), controller_error=failure,
                mechanical_validation=not faults, validation=admission,
                scoring_error=scoring_error, duration_s=tick*DT, low_mm=checks['storage_mm'][2],
                inspection=checks, travel_m=offset.tolist(),
                peak_tilt_deg=float(np.degrees(peak_tilt)), peak_arm_nm=task.peak_torque.tolist(),
                peak_wheel_rpm=peak_speed*30/np.pi, peak_wheel_nm=peak_torque, stages=robot.stages,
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
        print(source, result['controller_error'], result['scoring_error'], result['duration_s'],
              result['low_mm'], result['travel_m'], flush=True)
    modes = [mode for mode in ('box', 'sphere') if all(result['mechanical_validation']
             and result['inspection'][mode+'_ok'] for result in results)]
    passed = bool(modes) and all(result['success'] for result in results)
    print('Common extension modes:', modes, 'PASS' if passed else 'FAIL')
    if args.report:
        args.report.write_text(json.dumps(dict(chassis=CONFIG, arm=design, extension_modes=modes,
                                               passed=passed, production_verified=False, trials=results), indent=2))
    if not passed:
        raise SystemExit(1)
