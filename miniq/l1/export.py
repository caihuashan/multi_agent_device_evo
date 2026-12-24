import json
from pathlib import Path
import xml.etree.ElementTree as xml

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT/'config.json').read_text())
OUT = ROOT.parent/'out'/'l1'


def vector(values):
    return ' '.join(f'{value:.10g}' for value in values)


def export(config=CONFIG):
    source = ROOT.parent/'out'/config['source']
    assembly = json.loads((source/'assembly.json').read_text())
    report = assembly['report']
    if abs(report['ground_difference_mm'])>1e-5 or report['intersections_mm3']:
        raise ValueError('请先重建共面、无静态穿透的 L2 装配')
    parts = assembly['parts']
    dims = {key:value[0]/1000 for key,value in assembly['parameters'].items()}
    anchors = {name:np.array(item['anchor_mm'])/1000 for name,item in parts.items()}
    scene = trimesh.load(source/'MiniQ.glb',force='scene')
    geometry = {}
    for node in scene.graph.nodes_geometry:
        transform,key = scene.graph[node]
        mesh = scene.geometry[key].copy().apply_transform(transform)
        geometry.setdefault(node.rsplit('_',1)[0],[]).append((node,mesh))
    if set(geometry)!=set(parts) or abs(scene.extents[0]-dims['chassis.od'])>1e-5:
        raise ValueError('L2 GLB 与零件表或单位不匹配')
    (OUT/'meshes').mkdir(exist_ok=True,parents=True)
    camera,contact,mass = config['camera'],config['contact_estimate'],config['mass_estimate_g']
    radius = dims['wheel.od']/2
    height = radius-anchors['WHEEL_L'][2]
    ball = dims['caster.ball']/2
    model = xml.Element('mujoco',model='MiniQ')
    add = xml.SubElement
    add(model,'compiler',meshdir='meshes',angle='radian',inertiagrouprange='0 4')
    add(model,'option',timestep='.001',integrator='implicitfast',cone='elliptic',impratio='10')
    visual = add(model,'visual')
    add(visual,'global',offwidth=str(camera['width']),offheight=str(camera['height']))
    add(visual,'map',znear='.005',zfar='30')
    add(model,'statistic',center='0 .07 0',extent='.48')
    asset = add(model,'asset')
    add(asset,'texture',name='tiles',type='2d',builtin='checker',rgb1='.33 .39 .43',rgb2='.39 .45 .49',width='512',height='512')
    add(asset,'material',name='floor',texture='tiles',texrepeat='5 5',texuniform='true')
    world = add(model,'worldbody')
    add(world,'light',pos='-.4 -.3 1',dir='.3 .25 -1',diffuse='.85 .85 .85')
    add(world,'geom',name='floor',type='plane',size='1 1 .1',material='floor')
    add(world,'camera',name='phone',pos=f"0 0 {camera['height_m']}",fovy=str(camera['vertical_fov']))
    add(world,'camera',name='overview',pos='.25 -.27 .28',xyaxes='.8 .6 0 -.336 .448 .828',fovy='36')
    base = add(world,'body',name='car',pos=vector([0,0,height]))
    add(base,'freejoint',name='floating')
    actuator = add(model,'actuator')
    invisible = dict(group='4',rgba='0 0 0 0')
    isolated = dict(contype='0',conaffinity='0')
    collision = dict(contype='2',conaffinity='1',priority='2',solref='.005 1',**invisible)
    def friction(kind):
        return f'{contact[kind]} .0001 .00001'
    add(base,'geom',name='rim',type='cylinder',size=vector([dims['chassis.od']/2,dims['chassis.thickness']/2]),
        pos=vector([0,0,-dims['chassis.thickness']/2]),mass=str(mass['CHASSIS']/1000),friction=friction('rim'),**collision)
    hardware = [name for name in parts if name.startswith(('S_','POST_','UP_','LOW_'))]
    bindings = {}
    for name,meshes in geometry.items():
        kind = name.split('_')[0]
        center = anchors[name].copy()
        body = base
        if kind=='WHEEL':
            body = add(base,'body',name=name,pos=vector(center))
            add(body,'joint',name=name,type='hinge',axis='-1 0 0',armature=str(config['drive']['armature']),damping=str(config['drive']['drag']))
            add(body,'geom',name=name,type='cylinder',quat='1 0 1 0',size=vector([radius,dims['wheel.width']/2]),
                friction=friction('tire'),mass=str(mass[kind]/1000),**collision)
            add(actuator,'motor',name=name,joint=name,gear='1')
        if kind=='CASTER':
            center[2] += ball-dims['caster.height']
            body = add(base,'body',name=name,pos=vector(center))
            add(body,'joint',type='ball',damping=str(contact['ball_damping']))
            add(body,'geom',name=name,type='sphere',size=str(ball),mass=str(mass['ball']/1000),friction=friction('ball'),**collision)
        fixed_bounds = []
        for node,mesh in meshes:
            rolling = kind=='WHEEL' or (kind=='CASTER' and np.allclose(mesh.extents,2*ball,atol=.0001))
            target = body if rolling else base
            if rolling:
                mesh.apply_translation(-center)
            else:
                fixed_bounds.append(mesh.bounds)
            bindings[node] = target.get('name')
            mesh.export(OUT/'meshes'/f'{node}.stl')
            add(asset,'mesh',name=node,file=node+'.stl',inertia='shell')
            add(target,'geom',name=node,type='mesh',mesh=node,rgba=vector(mesh.visual.main_color/255),group='2',mass='0',**isolated)
        if kind not in ('CHASSIS','WHEEL'):
            if name in hardware:
                grams = mass['hardware_total']/len(hardware)
            elif kind=='MOTOR':
                grams = config['motor_spec']['mass_g']
            else:
                grams = mass[kind]-(mass['ball'] if kind=='CASTER' else 0)
            bounds = np.vstack(fixed_bounds)
            low,high = bounds.min(axis=0),bounds.max(axis=0)
            add(base,'geom',name='mass_'+name,type='box',pos=vector((low+high)/2),size=vector((high-low)/2),
                mass=str(grams/1000),**isolated,**invisible)
    cargo = config['cargo']
    half = np.array(cargo['size_m'])/2
    box = add(world,'body',name='cargo',pos=vector([*cargo['xy_m'],half[2]]))
    add(box,'freejoint',name='cargo_free')
    add(box,'geom',name='cargo',type='box',size=vector(half),mass=str(cargo['mass_kg']),priority='1',
        friction=friction('cargo'),rgba='1 .32 .055 1',solref='.005 1')
    xml.indent(model)
    xml.ElementTree(model).write(OUT/'miniq.xml',encoding='utf-8')
    metadata = dict(source=config['source'],parts=len(parts),radius=radius,track=report['track_mm']/1000,
                    bindings=bindings,config=config)
    (OUT/'model.json').write_text(json.dumps(metadata,indent=2))
    return OUT/'miniq.xml'


if __name__=='__main__':
    print(export())
