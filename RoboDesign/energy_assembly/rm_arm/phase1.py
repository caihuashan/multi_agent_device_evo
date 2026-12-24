import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from RoboDesign.energy_assembly.energy_rack import EnergyRack


ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / 'catalog.json').read_text())
BASE = np.array([0.37, -0.65, 0.1])
AXES = ['0 0 1', '0 -1 0', '0 -1 0', '0 0 1', '0 1 0', '1 0 0']
LIMITS = np.radians([180, 155, 155, 180, 90, 180])


def vector(values):
    return ' '.join(map(str, values))


def parts(design):
    if set(design) != {'links_m', 'tool_m', 'motors', 'gripper_motor', 'sensors'}:
        raise ValueError('Only design.json fields may be edited')
    if len(design['motors']) != 6 or len(design['links_m']) != 2:
        raise ValueError('Expected six motors and two link lengths')
    if not all(0.2 <= length <= 0.65 for length in design['links_m']) or not 0.14 <= design['tool_m'] <= 0.25:
        raise ValueError('Link or tool outside design envelope')
    names = design['motors'] + [design['gripper_motor']]
    motors = [CATALOG['motors'][name] for name in names]
    cost = {'cny': sum(motor['cny'] for motor in motors), 'usd': 0}
    for name, count in design['sensors'].items():
        if type(count) is not int or not 1 <= count <= {'sen0297': 2, 'vl53l1x': 1}.get(name, 0):
            raise ValueError('Phase 1 supports up to two finger pads and one ToF module')
        for currency in cost:
            cost[currency] += CATALOG['sensors'][name].get(currency, 0) * count
    return motors, {'motors': dict(Counter(names)), 'sensors': design['sensors'], 'subtotal': cost}


def build(scene, design, motors, turret_height=.13):
    add = ET.SubElement
    add(scene, 'compiler', angle='radian')
    drives = add(scene, 'actuator')
    sensors = add(scene, 'sensor')
    base = add(scene.find('worldbody'), 'body', name='pedestal', pos=vector(BASE))
    add(base, 'geom', type='cylinder', pos='0 0 -0.05', size='0.12 0.05', material='steel')
    turret = add(base, 'body', name='turret')
    add(turret, 'geom', type='cylinder', size=f'0.054 {turret_height/2}', pos=f'0 0 {turret_height/2}',
        material='black', mass=str(motors[0]['mass_g'] / 1000 + 0.15))
    upper = add(turret, 'body', name='upper', pos=f'0 0 {turret_height}')
    fore = add(upper, 'body', name='fore', pos=f"{design['links_m'][0]} 0 0")
    wrist = add(fore, 'body', name='wrist', pos=f"{design['links_m'][1]} 0 0")
    for index, body in enumerate([turret, upper, fore, wrist, wrist, wrist]):
        name = f'axis_{index}'
        limit = LIMITS[index]
        add(body, 'joint', name=name, axis=AXES[index], range=f'{-limit} {limit}', damping='0.6', armature='0.015')
        if body in (turret, upper, fore):
            torque = motors[index]['rated_nm']
            add(drives, 'motor', joint=name, name=name, ctrlrange=f'{-torque} {torque}')
        add(sensors, 'jointpos', joint=name, name=name)
    for index, body in enumerate([upper, fore], 1):
        length = design['links_m'][index - 1]
        diameter, height = motors[index]['size_mm']
        add(body, 'geom', type='cylinder', zaxis='0 1 0', size=f'{diameter/2000} {height/2000}',
            material='black', mass=str(motors[index]['mass_g'] / 1000))
        add(body, 'geom', type='box', pos=f'{length/2} 0 0', size=f'{length/2} 0.018 0.022',
            material='aluminum', mass=str(length * 0.65))
    tool = design['tool_m']
    add(wrist, 'geom', type='cylinder', zaxis='1 0 0', pos='0.035 0 0', size='0.045 0.06',
        material='black', mass=str(sum(motor['mass_g'] for motor in motors[3:6]) / 1000))
    add(wrist, 'geom', type='box', pos=f'{tool-0.065} 0 0', size='0.016 0.057 0.025',
        material='steel', mass=str(motors[6]['mass_g'] / 1000 + 0.12))
    add(wrist, 'site', name='tcp', pos=f'{tool} 0 0', size='0.002', rgba='0 0 0 0')
    for side, sign in [('left', 1), ('right', -1)]:
        finger = add(wrist, 'body', name=side, pos=f'{tool-0.014} {sign*0.046} 0')
        add(finger, 'joint', name=side, type='slide', axis=f'0 {-sign} 0', range='0 0.016', damping='4')
        add(finger, 'geom', type='box', size='0.036 0.004 0.014', material='black', mass='0.04')
        if design['sensors'].get('sen0297', 0) >= (1 if sign == 1 else 2):
            add(finger, 'site', name=side, type='box', size='0.036 0.0045 0.014', rgba='0 0 0 0')
            add(sensors, 'touch', name=side, site=side)
    if 'vl53l1x' in design['sensors']:
        add(wrist, 'site', name='tof', pos=f'{tool-0.047} 0 0', zaxis='1 0 0', size='0.002', rgba='0 0 0 0')
        add(sensors, 'rangefinder', site='tof', name='tof', cutoff='4')


def solutions(design, target, frame, turret_height=.13):
    delta = target - frame[:, 0] * design['tool_m'] - (BASE + [0, 0, turret_height])
    first, second = design['links_m']
    cosine = (delta @ delta - first**2 - second**2) / (2 * first * second)
    if abs(cosine) > 1:
        return
    yaw = np.arctan2(delta[1], delta[0])
    slope = np.arctan2(delta[2], np.linalg.norm(delta[:2]))
    for elbow in [-np.arccos(cosine), np.arccos(cosine)]:
        pitch = slope - np.arctan2(second * np.sin(elbow), first + second * cosine)
        fore = Rotation.from_euler('ZY', [yaw, -pitch-elbow])
        angles = (fore.inv() * Rotation.from_matrix(frame)).as_euler('ZYX')
        joints = np.array([yaw, pitch, elbow, *angles])
        if np.all(abs(joints) <= LIMITS):
            yield joints


def evaluate(rack, design, motors):
    model, data = rack.model, rack.data
    start = model.joint('axis_0').qposadr[0]
    dof = model.joint('axis_0').dofadr[0]
    arm = slice(dof, dof + 6)
    rated = np.array([motor['rated_nm'] for motor in motors[:6]])
    payload = model.body_mass[rack.ids[0]]
    jac = np.zeros((3, model.nv))
    report = {}
    for name, tip, axis in zip(rack.pegs, rack.tips, rack.axes):
        forward = np.cross(axis, [1, 0, 0])
        if name == 'assembly_peg_0':
            forward = np.array([0., 0., -1.])
        elif forward[1] < 0:
            forward *= -1
        forward -= axis * (axis @ forward)
        forward /= np.linalg.norm(forward)
        frame = np.column_stack([forward, np.cross(axis, forward), axis])
        for label, offset in [('seat', 0), ('clear', 0.13)]:
            target = tip + axis * (0.075 - rack.depth + offset)
            best = {'status': 'unreachable'}
            for joints in solutions(design, target, frame):
                data.qpos[start:start+6] = joints
                mj.mj_forward(model, data)
                tcp = data.site('tcp')
                if not (np.allclose(tcp.xpos, target, atol=1e-6) and np.allclose(tcp.xmat.reshape(3, 3), frame, atol=1e-6)):
                    raise ValueError('IK mismatch')
                contacts = model.geom_bodyid[data.contact.geom]
                if np.any(contacts >= model.body('pedestal').id):
                    if best['status'] == 'unreachable':
                        best = {'status': 'collision'}
                    continue
                mj.mj_jacSite(model, data, jac, None, tcp.id)
                load = -model.opt.gravity * payload
                if not offset:
                    load = load + axis * np.linalg.norm(load) * rack.settings['force_weight_multiplier']
                torque = data.qfrc_bias[arm] + jac[:, arm].T @ load
                ratio = float(max(abs(torque) / rated))
                if ratio < best.get('ratio', np.inf):
                    best = {'status': 'ok' if ratio <= 0.8 else 'torque', 'ratio': ratio,
                            'nm': torque.round(3).tolist(), 'rad': joints.tolist()}
            report[f'{name}/{label}'] = best
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--design', type=Path, default=ROOT / 'design.json')
    parser.add_argument('--record', help='reason for this design revision')
    parser.add_argument('--preview', type=Path)
    parser.add_argument('--pose', default='resource_peg_1/seat')
    args = parser.parse_args()
    design = json.loads(args.design.read_text())
    motors, bom = parts(design)
    rack = EnergyRack(add_robot=lambda scene: build(scene, design, motors))
    results = evaluate(rack, design, motors)
    print(bom)
    for name, result in results.items():
        print(name, result['status'], round(result.get('ratio', 0), 3), result.get('nm', ''))
    print('Static poses:', sum(item['status'] == 'ok' for item in results.values()), '/', len(results))
    if args.record:
        history = ROOT / 'revisions'
        history.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        record = dict(reason=args.record, design=design, bom=bom, poses=results)
        with (history / f'{stamp}.json').open('x') as output:
            json.dump(record, output, ensure_ascii=False, indent=2)
    if args.preview:
        rack.data.qpos[-8:-2] = results[args.pose]['rad']
        mj.mj_forward(rack.model, rack.data)
        camera = mj.MjvCamera()
        mj.mjv_defaultCamera(camera)
        camera.lookat[:] = [0.45, -0.15, 0.45]
        camera.distance, camera.azimuth, camera.elevation = 2.15, 66, -25
        with mj.Renderer(rack.model, height=1100, width=1600) as renderer:
            renderer.update_scene(rack.data, camera=camera)
            Image.fromarray(renderer.render()).save(args.preview)


if __name__ == '__main__':
    main()
