import json
import math
from pathlib import Path

import numpy as np

from marsi.strength import rate_assembly


ROOT = Path(__file__).resolve().parents[1]
CAT = json.loads((ROOT / 'config' / 'catalog.json').read_text())


def vector(values, length):
    if not isinstance(values, list) or len(values) != length or not all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    ):
        raise ValueError(f'Expected {length} finite numbers')
    return np.array(values, dtype=float)


def compile_part(raw):
    kind = raw['material']
    spec = CAT['materials'][kind]
    center = vector(raw['center_mm'], 3)
    angle, = vector([raw.get('yaw_deg', 0)], 1)
    shape = spec['shape']
    keys = {'material', 'center_mm', 'yaw_deg'}
    if shape == 'tube':
        keys.update(['stock', 'length_mm'])
        price = spec['stock_cny_mm'][raw['stock']]
        diameter, wall = map(float, raw['stock'].split('x'))
        length, = vector([raw['length_mm']], 1)
        size = np.array([diameter, length, diameter])
        volume = math.pi * wall * (diameter - wall) * length
        cost = price * length + 2 * spec['cut_cny_end']
    else:
        keys.add('size_mm')
        size = vector(raw['size_mm'], 3)
        thick, width, height = size
        volume = np.prod(size)
        if shape == 'sheet':
            area_rate = spec['stock_cny_cm2'].get(str(int(thick))) if thick.is_integer() else None
            if area_rate is None:
                raise ValueError('Unavailable plate thickness')
            cost = width * height / 100 * area_rate + 2 * (width + height) * spec['cut_cny_mm']
        else:
            cost = volume / 1000 * spec['density_g_cm3'] * spec['print_cny_g']
    if set(raw) - keys or min(size) < spec.get('min_mm', 1) or max(size) > 100 or abs(angle) > 180:
        raise ValueError(f'Invalid part: {raw}')
    radians = math.radians(angle)
    axes = np.array([[math.cos(radians), math.sin(radians)], [-math.sin(radians), math.cos(radians)]])
    extent = np.r_[size[:2] @ np.abs(axes), size[2]] / 2
    limits = CAT['envelope']
    low, high = center - extent, center + extent
    if (low[0] < limits['x_mm'][0] - 1e-6 or high[0] > limits['x_mm'][1] + 1e-6
            or abs(center[1]) + extent[1] > limits['abs_y_mm'] + 1e-6
            or low[2] < limits['z_mm'][0] or high[2] > limits['z_mm'][1]):
        raise ValueError('Part outside front assembly envelope')
    return dict(kind=kind, center=center, size=size, axes=axes, yaw=angle, wall_mm=wall if shape == 'tube' else None,
                mass_g=volume * spec['density_g_cm3'] / 1000, cost=cost)


def separation(first, second):
    axes = np.vstack([first['axes'], second['axes']])
    delta = first['center'] - second['center']
    radii = sum(abs(axes @ part['axes'].T) @ part['size'][:2] / 2 for part in (first, second))
    return max(max(abs(axes @ delta[:2]) - radii), abs(delta[2]) - (first['size'][2] + second['size'][2]) / 2)


def compile_design(design):
    if set(design) != {'cars', 'camera'} or len(design['cars']) != 2:
        raise ValueError('One overhead camera and two cars required')
    policy, base, sensor = (CAT[key] for key in ('price_policy', 'base', 'sensor'))
    rate = policy['frozen_cny_per_usd']
    camera = CAT['cameras'][design['camera']]
    bill = {'chassis_pair': 2 * base['bare_cny'], 'three_microbits': 3 * base['controller_budget_cny'],
            'camera': round(camera['usd'] * rate, 2)}
    assemblies = []
    for index, car in enumerate(design['cars']):
        if set(car) - {'parts', 'sensor_on', 'mount'} or not 1 <= len(car['parts']) <= CAT['envelope']['max_parts']:
            raise ValueError('Invalid parts list')
        parts = [compile_part(raw) for raw in car['parts']]
        chassis = dict(center=np.array([0, 0, 30]), size=np.array([80, 56, 18]), axes=np.eye(2))
        for number, part in enumerate(parts):
            if any(separation(part, other) < -.01 for other in [chassis, *parts[:number]]):
                raise ValueError('Overlapping parts')
        frontier = [chassis]
        while frontier:
            next_level = []
            for number, part in enumerate(parts):
                if 'load_path' in part:
                    continue
                for support in frontier:
                    if separation(part, support) <= .01:
                        part['load_path'] = [number, *support.get('load_path', [])]
                        next_level.append(part)
                        break
            frontier = next_level
        if any('load_path' not in part for part in parts):
            raise ValueError('Disconnected part or missing chassis mount')
        roots = [part for part in parts if len(part['load_path']) == 1]
        if len(roots) != 1:
            raise ValueError('One shared pair of chassis anchors requires exactly one root plate or tube')
        root = roots[0]
        root['mount'] = car.get('mount', 'standard')
        kits = CAT['strength_policy']['mount']['kits']
        if not isinstance(root['mount'], str) or root['mount'] not in kits:
            raise ValueError('Choose standard or reinforced mount')
        kit = kits[root['mount']]
        bill[f'car{index}_mount'] = kit['cost_cny']
        attached = car.get('sensor_on')
        if attached is not None:
            if type(attached) is not int or not 0 <= attached < len(parts):
                raise ValueError('Invalid force sensor index')
            support = parts[attached]
            if support['kind'] == 'al6061' or min(support['size'][1:]) < sensor['diameter_mm']:
                raise ValueError('Sensor requires a flat mounting surface')
            normal = support['axes'][0]
            offset = (support['size'][0] + sensor['thickness_mm']) / 2
            patch = dict(center=support['center'] + np.r_[normal, 0]*offset, axes=support['axes'],
                         size=np.array([sensor['thickness_mm'], sensor['diameter_mm'], sensor['diameter_mm']]))
            half = patch['size'][:2] @ abs(patch['axes'])/2
            if (normal[0] <= 0 or patch['center'][0]+half[0] > CAT['envelope']['x_mm'][1]
                    or abs(patch['center'][1])+half[1] > CAT['envelope']['abs_y_mm']
                    or any(separation(patch, other) < -.01 for other in parts)):
                raise ValueError('Sensor face obstructed or outside front assembly')
            support['sensor_center'] = patch['center']
            bill[f'car{index}_sensor'] = sensor['usd'] * rate
        for number, part in enumerate(parts):
            part['sensor'] = number == attached
            part['mass_g'] += kit['mass_g'] if part is root else policy['joint_per_piece_g']
            if part['sensor']:
                part['mass_g'] += sensor['estimated_g']
            fee = 0 if part is root else policy['joint_per_piece_cny']
            bill[f'car{index}_part{number}'] = float(round(part['cost'] + fee, 2))
        rate_assembly(parts, CAT['strength_policy'])
        if sum(part['mass_g'] for part in parts) > CAT['envelope']['max_added_g']:
            raise ValueError('Over 25 g per vehicle')
        assemblies.append(parts)
    return camera, assemblies, dict(items_cny=bill, total_cny=round(sum(bill.values()), 2),
                                   strength=[[part['strength'] for part in parts] for parts in assemblies],
                                   added_g=[round(sum(part['mass_g'] for part in parts), 4) for parts in assemblies])
