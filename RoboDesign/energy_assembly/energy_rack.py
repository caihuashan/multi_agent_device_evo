import argparse
import io
import json
import time
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from PIL import Image


ASSETS = Path.home() / 'Desktop/Squirtle/cap-x/capx/envs/assets/rmul2026'


def fiberglass_texture():
    rows, cols = np.indices((256, 256))
    warp = (rows + cols) / 32
    weft = (rows - cols) / 32
    across = (np.floor(warp) + np.floor(weft)) % 2 == 0
    strand = np.where(across, warp, weft)
    brightness = (22 + 11 * across + 12 * np.sin(np.pi * (strand % 1))
                  + 3 * np.cos(12 * np.pi * strand))
    buffer = io.BytesIO()
    Image.fromarray(brightness.astype('uint8')).convert('RGB').save(buffer, format='PNG')
    return buffer.getvalue()


def add_visuals(scene, assets, rack, assembly, unit):
    library = scene.find('asset')
    files = {'weave.png': fiberglass_texture()}
    ET.SubElement(library, 'texture', name='weave', type='2d', file='weave.png')
    ET.SubElement(library, 'material', name='fiberglass', texture='weave',
                  specular='0.19', shininess='0.36')
    ET.SubElement(library, 'material', name='aluminum', rgba='0.64 0.67 0.71 1',
                  specular='0.85', shininess='0.28')
    ET.SubElement(library, 'material', name='steel', rgba='0.46 0.49 0.53 1',
                  specular='0.95', shininess='0.55')
    for name, value in [('black', '0.055'), ('white', '0.88')]:
        ET.SubElement(library, 'material', name=name, rgba=f'{value} {value} {value} 1',
                      specular='0.26', shininess='0.42')

    def add_part(body, mesh, material):
        name = body.get('name') + '_' + material
        filename = name + '.stl'
        if material == 'fiberglass':
            filename = name + '.obj'
            vertices = mesh.vertices
            uv = vertices[:, [0, 2]] + vertices[:, 1:2] * [0.7, -0.7]
            mesh.visual = trimesh.visual.TextureVisuals(uv=uv / 0.032)
            files[filename] = mesh.export(file_type='obj', write_texture=False).encode()
        else:
            files[filename] = mesh.export(file_type='stl')
        ET.SubElement(library, 'mesh', name=name, file=filename)
        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name,
                      material=material, contype='0', conaffinity='0', density='0', group='1')

    rack.remove(rack.find("geom[@name='resource_visual']"))
    parts = trimesh.load(assets / 'resource.stl').split(only_watertight=False, repair=False)
    for upper, material in [(True, 'fiberglass'), (False, 'aluminum')]:
        selected = [part for part in parts if (part.bounds[0, 2] > 0.5) == upper]
        add_part(rack, trimesh.util.concatenate(selected), material)

    assembly.remove(assembly.find("geom[@name='assembly_visual']"))
    groups = {'steel': [], 'aluminum': [], 'fiberglass': []}
    tip = np.fromstring(assembly.find("site[@name='assembly_peg_0']").get('pos'), sep=' ')
    for part in trimesh.load(assets / 'assembly.stl').split(only_watertight=False, repair=False):
        lower, upper = part.bounds
        if np.all(lower <= tip) and np.all(tip <= upper):
            groups['steel'].append(part)
        elif lower[2] < 0.6 or upper[0] > 0:
            groups['aluminum'].append(part)
        else:
            groups['fiberglass'].append(part)
    for material, parts in groups.items():
        add_part(assembly, trimesh.util.concatenate(parts), material)

    unit.remove(unit.find("geom[@name='visual']"))
    shell = trimesh.load(assets / 'energy_unit_inside.stl', process=False)
    radius = np.linalg.norm(shell.triangles[:, :, :2], axis=2)
    waist = ((np.ptp(shell.triangles[:, :, 2], axis=1) > 0.06)
             & (radius.min(axis=1) > 0.027) & (radius.max(axis=1) < 0.0301))
    for mask, material in [(waist, 'white'), (~waist, 'black')]:
        add_part(unit, shell.submesh([mask], append=True, repair=False), material)
    return files


class EnergyRack:
    def __init__(self, assets=ASSETS, *, add_robot=None):
        metadata = json.loads((assets / 'scene_metadata.json').read_text())
        self.settings = metadata['magnetic_attachment']
        self.depth = metadata['initial_energy_pose']['insertion_depth']
        arena = ET.parse(assets / 'arena.xml')
        unit = ET.parse(assets / 'energy_unit_inside.xml')
        rack = arena.find(".//body[@name='resource_zone']")
        rack.attrib.update(pos='0 0 0', quat='1 0 0 0')
        assembly = arena.find(".//body[@name='assembly_zone']")
        assembly.attrib.update(pos='0.98 0 0', quat='0.92387953 0 0 0.38268343')
        scene = ET.fromstring('''<mujoco model="Six-slot energy rack">
            <option timestep="0.002"/>
            <visual><global offwidth="1600" offheight="1200"/>
                <headlight ambient="0.36 0.36 0.36" diffuse="0.45 0.45 0.45"/>
            </visual>
            <asset><texture type="skybox" builtin="gradient" width="512" height="512"
                rgb1="0.56 0.62 0.7" rgb2="0.86 0.89 0.93"/></asset>
            <worldbody>
                <light type="directional" pos="-1 -1 2" dir="1 1 -1.5" diffuse="0.55 0.55 0.55"/>
                <light pos="1 0.5 1.4" dir="-1 -0.5 -0.8" castshadow="false" diffuse="0.5 0.5 0.5"/>
                <geom type="plane" size="0 0 0.05" rgba="0.42 0.46 0.52 1" group="1"/>
            </worldbody>
        </mujoco>''')
        for mesh in arena.findall('asset/mesh') + unit.findall('asset/mesh'):
            if mesh.get('name').startswith('field_') or 'file' in mesh.attrib:
                continue
            scene.find('asset').append(mesh)
        template = unit.find(".//body[@name='object']")
        files = add_visuals(scene, assets, rack, assembly, template)
        world = scene.find('worldbody')
        world.append(rack)
        world.append(assembly)
        for site in world.findall('.//site'):
            site.set('rgba', '0 0 0 0')
        self.pegs = [site.get('name') for site in rack.findall('site')]
        if len(self.pegs) != 6:
            raise ValueError('Expected six resource pegs')
        self.pegs.append('assembly_peg_0')
        for index, site in enumerate(rack.findall('site')):
            body = deepcopy(template)
            prefix = f'energy_{index}'
            tip = np.fromstring(site.get('pos'), sep=' ')
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, np.fromstring(site.get('quat'), sep=' '))
            center = tip + rotation[2::3] * (metadata['energy_unit']['height'] / 2 - self.depth)
            body.attrib.update(name=prefix, pos=' '.join(map(str, center)), quat=site.get('quat'))
            for child in body:
                if 'name' in child.attrib:
                    child.set('name', prefix + '_' + child.get('name'))
            ET.SubElement(body, 'freejoint', name=prefix)
            world.append(body)
        for geom in world.findall('.//geom[@group="0"]'):
            geom.set('rgba', '0 0 0 0')
        if add_robot is not None:
            add_robot(scene)
        self.model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'), assets=files)
        self.data = mj.MjData(self.model)
        mj.mj_forward(self.model, self.data)
        self.ids = np.array([self.model.body(f'energy_{index}').id for index in range(6)])
        self.mouths = [self.model.site(f'energy_{index}_bore_mouth').id for index in range(6)]
        sites = [self.data.site(name) for name in self.pegs]
        self.axes = np.array([site.xmat[2::3] for site in sites])
        self.tips = np.array([site.xpos for site in sites])

    def attachments(self):
        settings = self.settings
        offset = self.data.site_xpos[self.mouths, None] - self.tips
        axial = (offset * self.axes).sum(axis=2)
        radial = np.linalg.norm(offset - axial[:, :, None] * self.axes, axis=2)
        gap = axial + self.depth
        alignment = self.data.xmat[self.ids, 2::3] @ self.axes.T
        return ((gap >= -settings['inward_tolerance']) & (gap <= settings['capture_distance'])
                & (radial <= settings['radial_tolerance'])
                & (alignment >= np.cos(settings['angular_tolerance'])))

    def step(self, *, internal_loads=False):
        weight = self.model.body_mass[self.ids, None] * np.linalg.norm(self.model.opt.gravity)
        force = -self.settings['force_weight_multiplier'] * weight * (self.attachments() @ self.axes)
        self.data.xfrc_applied[self.ids, :3] += force
        try:
            mj.mj_step(self.model, self.data)
            if internal_loads:
                mj.mj_rnePostConstraint(self.model, self.data)
        finally:
            self.data.xfrc_applied[self.ids, :3] -= force


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--preview', type=Path)
    args = parser.parse_args()
    rack = EnergyRack(args.assets)
    model, data = rack.model, rack.data
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.55, 0, 0.46]
    camera.distance, camera.azimuth, camera.elevation = 1.95, 98, -19
    if args.check or args.preview:
        for _ in range(1500):
            rack.step()
            if not np.array_equal(rack.attachments(), np.eye(6, len(rack.pegs))):
                raise RuntimeError(f'Attachment lost at {data.time}: {rack.attachments()}')
        print(f'{data.time:.2f}s: 6/6 attached, contacts={data.ncon}')
        if args.preview:
            with mj.Renderer(model, height=1100, width=1600) as renderer:
                renderer.update_scene(data, camera=camera)
                Image.fromarray(renderer.render()).save(args.preview)
        return
    from mujoco import viewer

    with viewer.launch_passive(model, data) as window:
        window.cam.lookat[:] = camera.lookat
        window.cam.distance, window.cam.azimuth, window.cam.elevation = (
            camera.distance, camera.azimuth, camera.elevation)
        while window.is_running():
            start = time.monotonic()
            for _ in range(5):
                rack.step()
            window.sync()
            time.sleep(max(0, 5 * model.opt.timestep - (time.monotonic() - start)))


if __name__ == '__main__':
    main()
