"""Environment-owned checks. Only accept models and motor bindings built by the evaluator."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .rm_arm.envelope import Inspection, TOLERANCE, separation


@dataclass(frozen=True)
class Drive:
    actuator: str
    joint: str
    motor: str
    rated_nm: float


def mobile_drives(arm, wheel):
    keys = ('yaw', 'shoulder', 'elbow', 'wrist_3', 'wrist_4', 'wrist_5')
    drives = [Drive(f'axis_{index}', f'axis_{index}', key, arm[index]['rated_nm'])
              for index, key in enumerate(keys)]
    drives.append(Drive('grip', 'left', 'grip', arm[6]['rated_nm']))
    for index in range(4):
        name = f'wheel_{index}'
        drives.append(Drive(name, name, name, wheel['rated_nm']))
    return drives


def drive_fault(model, data, drive):
    actuator = mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, drive.actuator)
    if actuator < 0:
        return 'missing_transmission'
    joint = model.joint(drive.joint).id
    if (model.actuator_trntype[actuator] != mj.mjtTrn.mjTRN_JOINT
            or model.actuator_trnid[actuator, 0] != joint
            or model.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE
            or abs(model.actuator_gear[actuator, 0]) != 1):
        return 'unsupported_transmission'
    child = model.jnt_bodyid[joint]
    parent = model.body_parentid[child]
    motor, flange, output = [model.geom(f'{part}_{drive.motor}').id
                             for part in ('motor', 'flange', 'coupler')]
    for index in (motor, flange, output):
        direction = data.geom_xmat[index].reshape(3, 3)[:, 2]
        offset = data.geom_xpos[index] - data.xanchor[joint]
        if (model.geom_bodyid[index] != parent or model.body_jntnum[child] != 1
                or model.geom_type[index] != mj.mjtGeom.mjGEOM_CYLINDER
                or abs(direction @ data.xaxis[joint]) < .99999
                or np.linalg.norm(np.cross(offset, data.xaxis[joint])) > TOLERANCE):
            return 'misaligned_drive'

    def connected(first, second):
        return abs(separation(model, data, first, second, 2*TOLERANCE)) <= TOLERANCE

    if not (connected(motor, flange) and connected(flange, output)
            and any(connected(output, index) for index in np.flatnonzero(model.geom_bodyid == child))):
        return 'disconnected_output'
    return None


def geometry_faults(checks):
    faults = []
    if not checks['storage_ok']:
        faults.append('storage')
    if not (checks['box_ok'] or checks['sphere_ok']):
        faults.append('extension')
    if checks['interference']:
        faults.append('interference')
    if not checks['motors_ok']:
        faults.append('motor_clearance')
    if checks['disconnected']:
        faults.append('disconnected_parts')
    return faults


def preflight(inspection, drives, waypoints=()):
    """Sample the folded pose and optional joint-space path without advancing physics."""
    model, data = inspection.model, inspection.data
    failures = {}
    for drive in drives:
        fault = drive_fault(model, data, drive)
        if fault:
            failures[drive.actuator] = fault
    expected = [drive.actuator for drive in drives]
    if [model.actuator(index).name for index in range(model.nu)] != expected:
        failures['layout'] = 'unexpected_actuators'
    joints = np.array([model.joint(drive.joint).id for drive in drives], dtype=int)
    dofs = model.jnt_dofadr[joints]
    peak = np.abs(data.qfrc_bias[dofs])
    faults = []
    if waypoints:
        original = data.qpos.copy()
        try:
            for target in waypoints:
                indices = [model.joint(name).id for name in target]
                addresses = model.jnt_qposadr[indices]
                start = data.qpos[addresses].copy()
                goal = np.array(list(target.values()))
                lower, upper = model.jnt_range[indices].T
                if not np.isfinite(goal).all() or np.any(model.jnt_limited[indices] & ((goal < lower) | (goal > upper))):
                    faults.append('joint_limits')
                    break
                steps = max(1, int(np.ceil(np.max(abs(goal-start))/np.radians(1))))
                for pose in np.linspace(start, goal, steps+1)[1:]:
                    data.qpos[addresses] = pose
                    mj.mj_forward(model, data)
                    inspection.sample('deploy_preview')
                    peak = np.maximum(peak, abs(data.qfrc_bias[dofs]))
        finally:
            data.qpos[:] = original
            mj.mj_forward(model, data)
    overloads = {drive.joint: dict(required_nm=float(load), rated_nm=drive.rated_nm)
                 for drive, load, joint in zip(drives, peak, joints)
                 if model.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE and load > drive.rated_nm}
    checks = inspection.report()
    faults.extend(geometry_faults(checks))
    if failures:
        faults.append('transmission')
    if overloads:
        faults.append('holding_torque')
    return dict(passed=not faults, faults=faults, drive_faults=failures, overloads=overloads,
                inspection=checks, motion_sampled=bool(waypoints) and 'joint_limits' not in faults)


def static_geometry(model, motor_groups, folded):
    """Geometry-only audit of a trusted static CAD export, never a dynamic admission."""
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    ids = np.flatnonzero(model.geom_type != mj.mjtGeom.mjGEOM_PLANE)
    inspection = Inspection(model, data, ids, motor_groups, data.body(0), np.zeros(3),
                            phase='low' if folded else 'open')
    checks = inspection.report()
    faults = geometry_faults(checks)
    if not folded:
        checks['storage_ok'] = checks['storage_mm'] = None
    return dict(geometry_ok=not faults, faults=faults, inspection=checks, dynamic_admission=False)
