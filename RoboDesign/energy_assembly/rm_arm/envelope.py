from itertools import combinations

import mujoco as mj
import numpy as np
from scipy.spatial.distance import cdist


STORAGE = np.array([.600, .600, .250])
EXPANDED = np.array([1.200, 1.200, 1.100])
SPHERE_RADIUS = .750
MOTOR_GAP = .001
TOLERANCE = .0001


def separation(model, data, first, second, limit):
    if model.geom_type[first] == model.geom_type[second] == mj.mjtGeom.mjGEOM_CYLINDER:
        axis = data.geom_xmat[first, 2::3]
        other = data.geom_xmat[second, 2::3]
        if abs(axis @ other) > 1 - 1e-12:
            delta = data.geom_xpos[first] - data.geom_xpos[second]
            height = axis @ delta
            radius, half = (model.geom_size[first] + model.geom_size[second])[:2]
            radial = np.linalg.norm(delta - height*axis) - radius
            axial = abs(height) - half
            return np.hypot(radial, axial) if min(radial, axial) > 0 else max(radial, axial)
    return mj.mj_geomDistance(model, data, first, second, limit, None)


def bounds(positions, rotations, sizes, cylinders, spheres):
    extent = (abs(rotations) @ sizes[:, :, None])[:, :, 0]
    axes = rotations[cylinders, :, 2]
    extent[cylinders] = (abs(axes)*sizes[cylinders, 1:2]
                         + np.sqrt(np.maximum(0, 1-axes**2))*sizes[cylinders, :1])
    extent[spheres] = sizes[spheres, :1]
    return positions-extent, positions+extent


def farthest(relative, rotations, sizes, cylinders, spheres):
    local = abs((relative[:, None, :] @ rotations)[:, 0])
    squared = np.sum((local+sizes)**2, axis=1)
    radial = np.linalg.norm(local[cylinders, :2], axis=1)
    squared[cylinders] = ((radial+sizes[cylinders, 0])**2
                          + (local[cylinders, 2]+sizes[cylinders, 1])**2)
    squared[spheres] = (np.linalg.norm(local[spheres], axis=1)+sizes[spheres, 0])**2
    return np.sqrt(squared.max())


class Inspection:
    @classmethod
    def mobile(cls, task, deck_offset):
        ids = np.flatnonzero(task.model.geom_bodyid >= task.robot_id)
        keys = [task.model.geom(index).name[6:] for index in ids
                if task.model.geom(index).name.startswith('motor_')]
        if len(keys) != 11:
            raise ValueError('Expected eleven independent motor bodies')
        groups = {f'{part}_{key}': key for key in keys
                  for part in ('motor', 'flange', 'plug', 'coupler', 'bolt0', 'bolt1', 'bolt2', 'bolt3')}
        return cls(task.model, task.data, ids, groups, task.data.body('pedestal'), deck_offset)

    def __init__(self, model, data, ids, motor_groups, base, deck_offset, phase='low'):
        self.model, self.data = model, data
        self.ids = np.asarray(ids)
        types = self.model.geom_type[self.ids]
        if not np.isin(types, [mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_SPHERE]).all():
            raise ValueError('Geometry not covered by inspection')
        self.cylinders = types == mj.mjtGeom.mjGEOM_CYLINDER
        self.spheres = types == mj.mjtGeom.mjGEOM_SPHERE
        self.sizes = self.model.geom_size[self.ids]
        self.base = base
        self.center = self.base.xpos.copy() + deck_offset
        self.center[2] = .480
        self.names = [model.geom(index).name or f'geom_{index}' for index in self.ids]
        groups = {self.names.index(name): key for name, key in motor_groups.items()}
        bodies = self.model.geom_bodyid[self.ids]
        radii = self.model.geom_rbound[self.ids]
        self.reach = radii[:, None]+radii[None, :]
        self.different = bodies[:, None] != bodies[None, :]
        self.motor_pair = np.zeros(self.reach.shape, dtype=bool)
        self.active = np.triu(np.ones_like(self.motor_pair), 1)
        for first, second in combinations(groups, 2):
            if groups[first] != groups[second]:
                self.motor_pair[min(first, second), max(first, second)] = True
        self.gap = 1.
        self.closest = None
        self.interference = None
        self.low = np.zeros(3)
        self.peak = np.zeros(3)
        self.radius = 0.
        self.frames = 0
        self.overlaps = {}
        self.neighbours = [set() for name in self.names]
        self.sample(phase)

    def disconnected(self):
        pending = [self.names.index('deck')]
        reached = set(pending)
        while pending:
            adjacent = self.neighbours[pending.pop()] - reached
            reached.update(adjacent)
            pending.extend(adjacent)
        return [name for index, name in enumerate(self.names) if index not in reached]

    def sample(self, phase):
        positions = self.data.geom_xpos[self.ids]
        rotations = self.data.geom_xmat[self.ids].reshape(-1, 3, 3)
        heading = self.base.xmat.reshape(3, 3)[:2, 0]
        cosine, sine = heading/np.linalg.norm(heading)
        axes = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])
        lower, upper = bounds(positions@axes.T, axes@rotations, self.sizes, self.cylinders, self.spheres)
        size = upper.max(axis=0)-np.minimum(lower.min(axis=0), [np.inf, np.inf, 0])
        self.peak = np.maximum(self.peak, size)
        if phase == 'low':
            self.low = np.maximum(self.low, size)
        radius = farthest(positions-self.center, rotations, self.sizes, self.cylinders, self.spheres)
        self.radius = max(self.radius, radius)
        threshold = self.motor_pair*max(self.gap, MOTOR_GAP)
        if not self.frames:
            threshold = np.maximum(threshold, 2*TOLERANCE)
        candidates = self.active & (cdist(positions, positions) < self.reach+threshold)
        first, second = np.nonzero(candidates)
        margin = threshold[first, second, None]
        close = np.all((upper[first]+margin >= lower[second]) & (upper[second]+margin >= lower[first]), axis=1)
        for left, right in zip(first[close], second[close]):
            limit = max(TOLERANCE, threshold[left, right])
            distance = separation(self.model, self.data, self.ids[left], self.ids[right], limit)
            if not self.frames and distance <= TOLERANCE:
                self.neighbours[left].add(right)
                self.neighbours[right].add(left)
            if self.motor_pair[left, right] and distance < self.gap:
                self.gap = distance
                self.closest = [self.names[left], self.names[right], phase]
            if distance < -TOLERANCE:
                pair = (self.names[left], self.names[right])
                record = [*pair, phase, distance*1000]
                if self.interference is None:
                    self.interference = record
                if pair not in self.overlaps or distance*1000 < self.overlaps[pair][-1]:
                    self.overlaps[pair] = record
        if not self.frames:
            self.active &= self.different
        self.frames += 1

    def report(self):
        return dict(frames=self.frames, storage_mm=(1000*self.low).tolist(),
                    peak_mm=(1000*self.peak).tolist(), fixed_sphere_radius_mm=1000*self.radius,
                    storage_ok=bool(np.all(self.low <= STORAGE)), box_ok=bool(np.all(self.peak <= EXPANDED)),
                    sphere_ok=bool(self.radius <= SPHERE_RADIUS), motor_gap_mm=1000*self.gap,
                    closest=self.closest, motors_ok=bool(self.gap >= MOTOR_GAP), interference=self.interference,
                    overlaps=list(self.overlaps.values()), disconnected=self.disconnected())
