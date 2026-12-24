import math
import time

import mujoco as mj
import numpy as np

from .cameras import FPS, onboard
from .energy_rack import EnergyRack
from .official_validator import geometry_faults, preflight
from .rm_arm.envelope import Inspection, TOLERANCE
from .rm_arm.mobile import BASE, DISTANCE
from .strength import StrengthMonitor
from .workspace import isolated


def command(values, drives):
    if not isinstance(values, dict) or set(values) != {drive.actuator for drive in drives}:
        raise ValueError('Return one torque per motor')
    result = []
    for drive in drives:
        value = values[drive.actuator]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Invalid torque: '+drive.actuator)
        result.append(value)
    return result


def motor_torque(request, rpm, spec):
    limit = spec['rated_nm']
    if request * rpm > 0 and abs(rpm) > spec['rated_rpm']:
        span = spec['no_load_rpm'] - spec['rated_rpm']
        limit *= max(0., (spec['no_load_rpm'] - abs(rpm)) / span)
    return max(-limit, min(limit, request))


def mounted(model, data, body, point):
    for index in np.flatnonzero(model.geom_bodyid == model.body(body).id):
        if model.geom(index).name.startswith('camera_'):
            continue
        local = data.geom_xmat[index].reshape(3, 3).T @ (point+BASE-data.geom_xpos[index])
        size = model.geom_size[index]+TOLERANCE
        shape = model.geom_type[index]
        if shape == mj.mjtGeom.mjGEOM_BOX and np.all(abs(local) <= size):
            return True
        if shape == mj.mjtGeom.mjGEOM_SPHERE and np.linalg.norm(local) <= size[0]:
            return True
        if shape == mj.mjtGeom.mjGEOM_CYLINDER and abs(local[2]) <= size[1] and np.linalg.norm(local[:2]) <= size[0]:
            return True
    return False


def trial(robot, source, seed, controller):
    rack = EnergyRack(add_robot=robot.install)
    model, data = rack.model, rack.data
    base = data.body('pedestal')
    ids = np.flatnonzero(model.geom_bodyid >= base.id)
    groups = {f'{part}_{drive.motor}': drive.motor for drive in robot.drives
              for part in ('motor', 'flange', 'plug', 'coupler', 'bolt0', 'bolt1', 'bolt2', 'bolt3')}
    inspection = Inspection(model, data, ids, groups, base, robot.offset)
    validation = preflight(inspection, robot.drives)
    strength = StrengthMonitor(model, data, robot.part_materials)
    faults = validation['faults']
    if any(not mounted(model, data, body, point) for body, point in robot.mounts):
        faults.append('unsupported_mount')
    points = stable = 0
    success = False
    error = None
    random = np.random.default_rng(seed)
    encoders = {key: data.joint(key) for key in robot.motor_specs}
    stats = {key: dict(peak_rpm=0., over_rated_s=0., limited_s=0.) for key in encoders}
    validation['motors'] = stats
    timestep = model.opt.timestep
    readings = {}
    target = rack.ids[source]
    expected = np.eye(6, 7, dtype=bool)
    expected[source, source] = False
    expected[source, 6] = True
    other = np.arange(6) != source
    tires = {model.geom(name).id for name in robot.tires}
    pads = {index for index in ids if index not in tires and model.geom(index).name.startswith('part_') and
            model.geom_matid[index] == model.material('black').id}
    loops = [(data.site(first), data.site(second)) for first, second in robot.loops]
    deadline = time.monotonic()+60
    if not faults:
        try:
            with onboard(model, robot.cameras) as capture, isolated(controller, 'step') as control:
                for tick in range(30000):
                    if tick % 5 == 0:
                        if time.monotonic() > deadline:
                            raise ValueError('Trial time limit')
                        for name, kind in robot.sensors.items():
                            raw = float(data.sensor(name).data[0])
                            if kind == 'sen0297' and tick % 50 == 0:
                                readings[name] = float(np.clip(raw+random.normal(0, .08), 0, 14.71))
                            if kind == 'vl53l1x' and tick % 20 == 0:
                                readings[name] = raw+random.normal(0, .003) if .04 <= raw <= 4 else None
                        motors = {key: [float(joint.qpos[0])+random.normal(0, 1e-5),
                                        float(joint.qvel[0])+random.normal(0, .0004)]
                                  for key, joint in encoders.items()}
                        obs = dict(slot=source, time=data.time, motors=motors, sensors=readings)
                        if capture:
                            obs['cameras'] = capture(data) if tick % round(1/(FPS*timestep)) == 0 else {}
                        values = control(obs)
                        requests = command(values, robot.drives)
                    for index, drive in enumerate(robot.drives):
                        key = drive.motor
                        rpm = float(encoders[key].qvel[0])*30/math.pi
                        torque = motor_torque(requests[index], rpm, robot.motor_specs[key])
                        data.ctrl[index] = torque
                        if torque != requests[index]:
                            stats[key]['limited_s'] += timestep
                    rack.step(internal_loads=bool(strength.sections))
                    if data.warning.number.any() or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                        faults.append('unstable')
                        break
                    for key, joint in encoders.items():
                        speed = abs(float(joint.qvel[0]))*30/math.pi
                        stats[key]['peak_rpm'] = max(stats[key]['peak_rpm'], speed)
                        if speed > robot.motor_specs[key]['rated_rpm']:
                            stats[key]['over_rated_s'] += timestep
                    if strength.sample(data):
                        faults.append(strength.failure['reason'])
                        break
                    inspection.sample('low' if tick < 300 else 'motion')
                    if inspection.interference or inspection.gap < .001:
                        break
                    if base.xmat[8] < math.cos(math.radians(5)):
                        faults.append('chassis_tilt')
                        break
                    if any(np.linalg.norm(first.xpos-second.xpos) > .0005 for first, second in loops):
                        faults.append('closure')
                        break
                    pairs = data.contact.geom
                    target_contacts = model.geom_bodyid[pairs] == target
                    touching = pads.intersection(pairs[:, ::-1][target_contacts])
                    attached = rack.attachments()
                    if not np.array_equal(attached[other], expected[other]):
                        raise ValueError('Other unit moved')
                    if tick < 300:
                        continue
                    parked = np.linalg.norm(base.xpos[:2]-BASE[:2]-[DISTANCE, 0]) <= .01
                    if len(touching) >= 2:
                        points = max(points, 20)
                        if not attached[source].any():
                            points = max(points, 65 if parked else 35)
                    seated = points >= 35 and parked and np.array_equal(attached, expected)
                    if seated:
                        points = max(points, 75 if touching else 90)
                    retracted = pads and all(np.linalg.norm(data.geom_xpos[index]-data.xpos[target]) > .09 for index in pads)
                    settled = np.linalg.norm(data.joint(f'energy_{source}').qvel[:3]) < .005
                    stable = stable+1 if seated and not touching and retracted and settled else 0
                    if stable >= 500:
                        points, success = 100, True
                        break
        except (ValueError, TypeError, OverflowError) as failure:
            error = str(failure)[:300]
        validation['inspection'] = inspection.report()
        faults.extend(geometry_faults(validation['inspection']))
    validation['strength'] = strength.report()
    validation['passed'] = not faults
    modes = [mode for mode in ('box', 'sphere') if not faults and validation['inspection'][mode+'_ok']]
    return dict(profile=str(source), mechanical_validation=not faults, validation=validation, modes=modes,
                duration_s=data.time, points=points if modes else 0, success=bool(success and modes), error=error)
