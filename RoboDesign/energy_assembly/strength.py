import math

import mujoco as mj
import numpy as np

from .rm_arm.envelope import TOLERANCE


AXES = ('Mx', 'My', 'Mz', 'Fx', 'Fy', 'Fz')
POLICY = dict(safety_factor=2., yield_mpa={'aluminum': 240., 'steel': 235.},
              modulus_mpa={'aluminum': 70000., 'steel': 200000.}, rule='independent')


def section_limits(material, span, width, height=None):
    """SI limits for a solid rectangle or circle; X runs along the member."""
    safety = POLICY['safety_factor']
    normal = POLICY['yield_mpa'][material]*1e6/safety
    shear = normal/math.sqrt(3)
    if height is None:
        area = math.pi*width**2/4
        inertia = math.pi*width**4/64
        bend_y = bend_z = normal*2*inertia/width
        torsion = shear*4*inertia/width
        transverse = .75*area*shear
    else:
        small, large = sorted((width, height))
        area = width*height
        inertia = large*small**3/12
        bend_y = normal*width*height**2/6
        bend_z = normal*height*width**2/6
        torsion = .208*shear*large*small**2
        transverse = 2*area*shear/3
    modulus = POLICY['modulus_mpa'][material]*1e6
    buckling = math.pi**2*modulus*inertia/((2*span)**2*safety)
    axial = min(normal*area, buckling)
    return np.array([torsion, bend_y, bend_z, axial, transverse, transverse])


class RootSection:
    def __init__(self, model, data, geom, material, anchor):
        self.geom = geom
        self.body = model.geom_bodyid[geom]
        self.root = model.body_rootid[self.body]
        size = model.geom_size[geom]
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
            axis = int(np.argmax(size))
            self.order = np.roll(np.arange(3), -axis)
            length, width, height = 2*size[self.order]
        else:
            self.order = np.array([2, 0, 1])
            length, width, height = 2*size[1], 2*size[0], None
        rotation = data.geom_xmat[geom].reshape(3, 3)[:, self.order]
        self.offset = float(np.clip((anchor-data.geom_xpos[geom]) @ rotation[:, 0], -length/2, length/2))
        span = length/2+abs(self.offset)
        self.limits = section_limits(material, span, width, height)
        self.inverse = 1/self.limits
        self.load = np.empty(6)
        self.peaks = np.zeros(6)
        self.record = dict(part=model.geom(geom).name, material=material, span_m=float(span),
                           limits=self.limits.tolist(), peak_ratio=0., peak_time_s=None, peak_load=None)

    def sample(self, data):
        frame = data.geom_xmat[self.geom].reshape(3, 3)[:, self.order]
        center = data.geom_xpos[self.geom]+self.offset*frame[:, 0]
        mj.mju_transformSpatial(self.load, data.cfrc_int[self.body], 1, center,
                                data.subtree_com[self.root], frame.ravel())
        absolute = np.abs(self.load)
        ratios = absolute*self.inverse
        index = int(ratios.argmax())
        ratio = float(ratios[index])
        if not math.isfinite(ratio):
            return dict(reason='nonfinite_load', part=self.record['part'], time_s=data.time)
        np.maximum(self.peaks, absolute, out=self.peaks)
        if ratio > self.record['peak_ratio']:
            self.record.update(peak_ratio=ratio, peak_time_s=data.time, peak_axis=AXES[index],
                               peak_load=self.load.tolist())
        if ratio >= 1:
            return dict(reason='structural_overload', part=self.record['part'], time_s=data.time,
                        axis=AXES[index], actual=float(self.load[index]), limit=float(self.limits[index]),
                        ratio=ratio)


class StrengthMonitor:
    def __init__(self, model, data, materials):
        self.sections = []
        self.unchecked = {}
        self.failure = None
        candidates = {}
        for name, material in materials.items():
            geom = model.geom(name).id
            body = model.geom_bodyid[geom]
            if not model.body(body).name.startswith('link_') or material not in POLICY['yield_mpa']:
                self.unchecked[name] = 'base_or_nonmetal'
                continue
            anchor = data.xanchor[model.body_jntadr[body]]
            local = data.geom_xmat[geom].reshape(3, 3).T @ (anchor-data.geom_xpos[geom])
            size = model.geom_size[geom]+TOLERANCE
            if model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
                mounted = np.all(abs(local) <= size)
            elif model.geom_type[geom] == mj.mjtGeom.mjGEOM_CYLINDER:
                mounted = np.linalg.norm(local[:2]) <= size[0] and abs(local[2]) <= size[1]
            else:
                self.unchecked[name] = 'not_a_beam'
                continue
            if mounted:
                candidates.setdefault(body, []).append((geom, material, anchor))
            else:
                self.unchecked[name] = 'not_at_root'
        for parts in candidates.values():
            if len(parts) == 1:
                self.sections.append(RootSection(model, data, *parts[0]))
            else:
                for geom, _, _ in parts:
                    self.unchecked[model.geom(geom).name] = 'ambiguous_root'

    def sample(self, data):
        for section in self.sections:
            failure = section.sample(data)
            if failure and not self.failure:
                self.failure = failure
        return self.failure

    def report(self):
        return dict(policy=POLICY, axes=list(AXES), failure=self.failure, unchecked=self.unchecked,
                    sections=[dict(section.record, peak_abs=section.peaks.tolist()) for section in self.sections])
