import re
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np

from .cameras import CAMERAS
from .official_validator import Drive
from .rm_arm.assembly import motor
from .rm_arm.mobile import BASE, CATALOG, CONFIG, WHEELS, add_platform, vector
from .workspace import validate_source


MATERIALS = {'aluminum': 2700, 'steel': 7850, 'rubber': 1100}


def fields(value, required, optional=''):
    if not isinstance(value, dict) or not set(required.split()) <= value.keys() <= set((required+' '+optional).split()):
        raise ValueError(f'Expected {required}; optional: {optional}')


def items(values, maximum, minimum=0):
    if not isinstance(values, list) or not minimum <= len(values) <= maximum:
        raise ValueError(f'Expected list of length {minimum}..{maximum}')
    return values


def numbers(values, count=3, lower=-1500, upper=1500):
    for value in items(values, count, count):
        if type(value) not in (float, int) or not lower <= value <= upper:
            raise ValueError(f'Expected {count} numbers in [{lower}, {upper}]')
    return np.array(values, dtype=float)


def direction(values):
    axis = numbers(values)
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError('Zero axis')
    return axis / np.linalg.norm(axis)


def identifier(name):
    if not isinstance(name, str) or not re.fullmatch('[a-z][a-z0-9_]{0,30}', name):
        raise ValueError('Invalid component name')
    return name


class Structure:
    def __init__(self, design):
        fields(design, 'structure_v1 controller')
        validate_source(design['controller'])
        spec = design['structure_v1']
        fields(spec, 'links', 'loops sensors cameras wheelbase_mm offset_mm deck_mm wheels')
        self.tires = set()
        self.custom = 'wheels' in spec
        if self.custom and 'wheelbase_mm' in spec:
            raise ValueError('Custom wheel positions replace wheelbase_mm')
        self.deck = np.r_[numbers(spec.get('deck_mm', [540, 320]), 2, 180, 600), 64]/1000
        self.offset = np.r_[numbers(spec.get('offset_mm', [0, 0]), 2, -136, 136), 0.] / 1000
        self.wheelbase = numbers([spec.get('wheelbase_mm', 440)], 1, 300, 488)[0]/1000
        if not self.custom and (self.wheelbase+.052 > self.deck[0] or self.deck[1] > .355):
            raise ValueError('Wheel mounts or track exceed available space')
        self.base = ET.Element('body', name='pedestal', pos=vector(BASE))
        self.nodes = {'base': self.base}
        self.drives = []
        self.motor_specs = {}
        self.part_materials = {}
        self.sensors = {}
        self.cameras = {}
        self.loops = []
        self.mounts = []
        self.counts = Counter()
        self.cost = 0.
        self.actuators = ET.Element('actuator')
        self.sensor = ET.Element('sensor')
        self.equalities = ET.Element('equality')
        for link in items(spec['links'], 32, 1):
            self.link(link)
        if self.custom:
            for key in items(spec['wheels'], 4, 4):
                node = self.nodes[identifier(key)]
                joint = node.find('joint')
                tire = node.find(f"geom[@name='part_{key}_0']")
                if (key not in self.motor_specs or joint is None or tire is None or tire.get('type') != 'cylinder'
                        or tire.get('material') != 'black' or tire.get('zaxis') != joint.get('axis')):
                    raise ValueError('Wheel requires a direct drive and coaxial rubber cylinder')
                delta = np.fromstring(tire.get('pos'), sep=' ')-np.fromstring(joint.get('pos'), sep=' ')
                if np.linalg.norm(np.cross(delta, np.fromstring(joint.get('axis'), sep=' '))) > .0001:
                    raise ValueError('Off-axis wheel')
                joint.attrib.pop('range')
                joint.set('limited', 'false')
                self.tires.add(tire.get('name'))
            if len(self.tires) != 4:
                raise ValueError('Expected four distinct wheels')
        if len(self.drives) <= len(self.tires):
            raise ValueError('No active joint')
        for index, loop in enumerate(items(spec.get('loops', []), 16)):
            fields(loop, 'parent child at axis')
            first, second = self.nodes[loop['parent']], self.nodes[loop['child']]
            if first is second:
                raise ValueError('Self loop')
            axis = direction(loop['axis'])
            for body in (first, second):
                self.mounts.append((body.get('name'), numbers(loop['at'])/1000))
            for end in (0, 1):
                point = numbers(loop['at'])/1000 + end*.005*axis
                names = [f'closure_{index}_{end}_{side}' for side in (0, 1)]
                for node, name in zip((first, second), names):
                    ET.SubElement(node, 'site', name=name, pos=vector(point), size='.001')
                ET.SubElement(self.equalities, 'connect', site1=names[0], site2=names[1])
                self.loops.append(names)
        for sensor in items(spec.get('sensors', []), 12):
            fields(sensor, 'name body model at axis')
            name = identifier(sensor['name'])
            model = sensor['model']
            if name in self.sensors or model not in ('sen0297', 'vl53l1x'):
                raise ValueError('Duplicate sensor or unsupported model')
            body = self.nodes[sensor['body']]
            self.mounts.append((body.get('name'), numbers(sensor['at'])/1000))
            touch = model == 'sen0297'
            ET.SubElement(body, 'site', name='sense_'+name, pos=vector(numbers(sensor['at'])/1000),
                          zaxis=vector(direction(sensor['axis'])), size='.0038' if touch else '.001')
            ET.SubElement(self.sensor, 'touch' if touch else 'rangefinder', site='sense_'+name, name=name)
            self.cost += CATALOG['sensors'][model]['usd']*7
            self.sensors[name] = model
        cameras = spec.get('cameras', [])
        if not isinstance(cameras, list):
            raise ValueError('Expected a list of onboard cameras')
        for camera in cameras:
            self.camera(camera)
        if not self.custom:
            for name in WHEELS:
                self.drive(name, CONFIG['wheel_motor'])
                self.tires.add('tire_'+name)
        self.cost = round(float(self.cost), 2)

    def camera(self, camera):
        fields(camera, 'name model body at axis up')
        name = identifier(camera['name'])
        key = identifier(camera['model'])
        body = self.nodes.get(identifier(camera['body']))
        if body is None or key not in CAMERAS or name in self.cameras:
            raise ValueError('Expected unique camera name, catalog model and robot body')
        spec = CAMERAS[key]
        mount = numbers(camera['at'])/1000
        forward = direction(camera['axis'])
        right = np.cross(forward, direction(camera['up']))
        if np.linalg.norm(right) < 1e-6:
            raise ValueError('Camera up cannot be parallel to axis')
        right /= np.linalg.norm(right)
        axes = vector(np.r_[right, np.cross(right, forward)])
        half = np.array(spec['size_mm'])/2000
        ET.SubElement(body, 'geom', name='camera_'+name, type='box', xyaxes=axes,
                      pos=vector(mount+forward*half[2]), size=vector(half),
                      mass=str(spec['mass_g']/1000), rgba='.06 .28 .16 1')
        ET.SubElement(body, 'camera', name='onboard_'+name, mode='fixed', xyaxes=axes,
                      pos=vector(mount+forward*2*half[2]), fovy=str(spec['fov_deg'][1]))
        self.mounts.append((body.get('name'), mount))
        self.cameras[name] = key
        self.cost += spec['cny']

    def drive(self, name, key):
        spec = CATALOG['motors'][key]
        self.counts[key] += 1
        if self.counts[key] > spec.get('quota', 32):
            raise ValueError('Motor quota exceeded')
        self.cost += spec['cny']
        self.motor_specs[name] = spec
        self.drives.append(Drive(name, name, name, spec['rated_nm']))

    def link(self, link):
        fields(link, 'name parent joint parts')
        name = identifier(link['name'])
        if name in self.nodes or (not self.custom and name in WHEELS):
            raise ValueError('Duplicate or reserved link name')
        parent = self.nodes[link['parent']]
        joint = link['joint']
        kind = joint['type']
        node = parent
        if kind == 'fixed':
            fields(joint, 'type')
        else:
            if kind not in ('motor_hinge', 'passive_hinge', 'passive_slide'):
                raise ValueError('Unsupported joint')
            driven = kind == 'motor_hinge'
            fields(joint, 'type at axis range' + (' motor' if driven else ''))
            node = ET.SubElement(parent, 'body', name='link_'+name)
            axis = direction(joint['axis'])
            at = numbers(joint['at'])/1000
            for body in (parent, node):
                self.mounts.append((body.get('name'), at))
            slide = kind == 'passive_slide'
            limit = 600 if slide else 360
            bounds = numbers(joint['range'], 2, -limit, limit)
            if not bounds[0] <= 0 <= bounds[1] or bounds[0] == bounds[1]:
                raise ValueError('Range must contain folded zero')
            ET.SubElement(node, 'joint', name=name, type='slide' if slide else 'hinge', axis=vector(axis),
                          pos=vector(at), range=vector(bounds/1000 if slide else np.radians(bounds)),
                          damping='2' if slide else '.003', armature='.0001' if driven else '0')
            if driven:
                self.drive(name, joint['motor'])
                spec = CATALOG['motors'][joint['motor']]
                plug = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
                center = at-axis*(spec['size_mm'][1]/2000+.010)
                motor(parent, name, spec, center, axis, plug/np.linalg.norm(plug))
                torque = spec['rated_nm']
                ET.SubElement(self.actuators, 'motor', name=name, joint=name, ctrlrange=f'{-torque} {torque}')
        self.nodes[name] = node
        for index, part in enumerate(items(link['parts'], 6, 1)):
            fields(part, 'shape at size material', 'axis')
            shape, material = part['shape'], part['material']
            count = {'box': 3, 'cylinder': 2, 'sphere': 1}[shape]
            size = numbers(part['size'], count, .5, 1200)/2000
            part_name = f'part_{name}_{index}'
            self.part_materials[part_name] = material
            ET.SubElement(node, 'geom', type=shape, name=part_name, size=vector(size),
                          pos=vector(numbers(part['at'])/1000), zaxis=vector(direction(part.get('axis', [0, 0, 1]))),
                          density=str(MATERIALS[material]), material='black' if material == 'rubber' else material,
                          friction='1.4 .01 .001' if material == 'rubber' else '.5 .005 .0001')
            self.cost += 200*max(size)

    def install(self, scene):
        ET.SubElement(scene, 'compiler', angle='radian')
        scene.extend([self.actuators, self.sensor, self.equalities])
        scene.find('worldbody').append(self.base)
        add_platform(scene, self.base, self.offset, self.wheelbase, self.deck, not self.custom)
