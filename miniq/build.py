import csv
import json
import argparse
from itertools import combinations
from pathlib import Path

import cadquery as cq
from manifold3d import CrossSection, FillRule
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import trimesh
from shapely.geometry import LineString
from shapely.ops import polygonize

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--base-only', action='store_true', help='仅导出原装底盘到 out/base')
parser.add_argument('--encoders', action='store_true', help='双 SEN0116 试装到 out/encoder')
parser.add_argument('--post-mm',type=float,help='指定隔离柱试装高度，输出至独立目录')
parser.add_argument('--step', action='store_true', help='兼容旧命令，默认始终导出 STEP')
args = parser.parse_args()
if args.base_only and args.encoders:
    parser.error('请选择裸底盘或编码器试装之一')
OUT = ROOT / ('out/base' if args.base_only else 'out/encoder' if args.encoders else 'out')
if args.post_mm is not None:
    if args.base_only or not np.isfinite(args.post_mm) or args.post_mm<=0:
        parser.error('柱高须为正数且不能用于裸底盘')
    OUT = ROOT/'out'/f"{'encoder' if args.encoders else 'romeo'}-{args.post_mm:g}mm"
OUT.mkdir(exist_ok=True,parents=True)
DXF = ROOT.parents[1] / '3_level_prompt/3_level_prompt/original/mini Robot chassis V1.1.DXF'


def layout():
    with DXF.open(encoding='latin1') as stream:
        lines = map(str.strip, stream)
        pairs = iter(zip(lines, lines))
        for pair in pairs:
            if pair == ('2', 'ENTITIES'):
                break
        entities = []
        for key, value in pairs:
            if key == '0':
                entities.append({})
            entities[-1][key] = value
    segments, pads, circles, marks = [], [], [], []
    for index, entity in enumerate(entities):
        if entity.get('8') == 'TOPSOLDER':
            if entity['0'] == 'TEXT':
                marks.append((entity['1'],float(entity['40']),[(float(entity['10']),float(entity['20']))]))
            elif entity['0']=='POLYLINE' and '42' not in entities[index+1]:
                marks.append(('',float(entity['40']),[(float(point['10']),float(point['20'])) for point in entities[index+1:index+3]]))
            continue
        if entity['0'] != 'POLYLINE' or entity['8'] not in ('MULTILAYER', 'KEEPOUTLAYER'):
            continue
        vertices = entities[index+1:index+3]
        ends = np.array([[float(point[axis]) for axis in ('10','20')] for point in vertices])
        bulges = [float(point.get('42', 0)) for point in vertices]
        if bulges == [1, 1]:
            if entity['8'] == 'MULTILAYER':
                pads.append((ends.mean(0), entity['5'], entity['40']))
            else:
                circles.append((np.linalg.norm(ends[1]-ends[0]), ends.mean(0)))
        elif bulges == [0, 0]:
            segments.append(ends)
        else:
            raise ValueError('未识别圆弧，需复核 DXF')
    diameter, origin = max(circles, key=lambda item:item[0])
    windows = [list(region.bounds) for region in polygonize([LineString((edge-origin).round(4)) for edge in segments])]
    holes = {}
    for center, handle, width in pads:
        key = tuple((center-origin).round(3))
        holes.setdefault(key, []).append(dict(handle=handle, width=width))
    if len(holes) != 68 or len(windows) != 12:
        raise ValueError(f'检查图纸版本：{len(holes)} 个中心、{len(windows)} 个窗口')
    return diameter, origin, windows, holes, marks


def artwork(marks, origin, interfaces):
    scale = 36
    half = 62*scale
    mask = Image.new('L',(2*half,2*half))
    draw = ImageDraw.Draw(mask)
    for label, size, points in marks:
        coords = [(round(half+(horizontal-origin[0])*scale),round(half-(vertical-origin[1])*scale)) for horizontal,vertical in points]
        if label:
            font = ImageFont.truetype('DejaVuSans.ttf',round(size*scale*1.28))
            draw.text(coords[0],label,fill=255,font=font,anchor='ls')
        else:
            draw.line(coords,255,width=max(2,round(size*scale)+1))
    for entry in interfaces:
        horizontal,vertical = entry['xy']
        if entry['diameter_key']=='chassis.preview' and 14<abs(vertical)<42:
            center = (half+horizontal*scale,half-vertical*scale)
            outer = (dim('chassis.preview')/2+.52)*scale
            draw.ellipse([center[0]-outer,center[1]-outer,center[0]+outer,center[1]+outer],outline=255,width=5)
    bitmap = cv2.morphologyEx(np.asarray(mask),cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    contours = cv2.findContours(bitmap,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
    paths = [(cv2.approxPolyDP(path,1.3,True)[:,0,:]-half)/[scale,-scale] for path in contours if cv2.contourArea(path)>15]
    decal = CrossSection(paths,FillRule.EvenOdd).simplify(.025).extrude(.012).translate((0,0,.008)).to_mesh()
    return trimesh.Trimesh(decal.vert_properties[:,:3],decal.tri_verts,process=False)


params = {}
sources = [ROOT/'romeo.csv', ROOT.parent/'MiniQ_L2.csv', ROOT/'estimates.csv']
if args.encoders:
    sources.append(ROOT/'encoder.csv')
for source in sources:
    with source.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            raw = row['实测值'] or row['初始值']
            if raw:
                params[row['参数ID']] = [float(raw), '实测' if row['实测值'] else row['初始值依据']]


if args.post_mm is not None:
    params['mount.height'] = [args.post_mm,'指定试装值']


def dim(name):
    value = params[name][0]
    if not np.isfinite(value) or value <= 0:
        raise ValueError(name)
    return value


def primitive(kind, pos, size, axis='z'):
    return kind, tuple(pos), size, axis


def box(pos, *dims):
    return primitive('box', pos, dims)


def cyl(pos, diameter, length, axis='z'):
    return primitive('cylinder', pos, (diameter, length), axis)


def make(spec):
    kind, pos, size, axis = spec
    if kind in ('turned', 'turned_z'):
        profile, angle, sweep = size
        body = cq.Workplane('XZ').polyline(profile).close().revolve(sweep,(0,0),(0,1))
        if kind == 'turned':
            body = body.rotate((0,0,0),(0,0,1),angle).rotate((0,0,0),(0,1,0),90)
    elif kind == 'rounded':
        dimensions, rounding = size
        body = cq.Workplane('XY').box(*dimensions).edges('|X').fillet(rounding)
    elif kind == 'box':
        body = cq.Workplane('XY').box(*size)
    elif kind == 'ball':
        body = cq.Workplane('XY').sphere(size/2)
    else:
        body = cq.Workplane('YZ' if axis == 'x' else 'XY').cylinder(size[1], size[0]/2)
    return body.translate(pos)


parts, solids, meshes, physical_meshes = {}, {}, [], []
scene = trimesh.Scene()
step = cq.Assembly(name='MiniQ')


def part(name, title, anchor, explode, parent, joint, keys):
    parts[name] = dict(title=title, anchor_mm=anchor, explode=explode, parent=parent, joint=joint,
                       parameters={key: params[key] for key in keys.split()})
    solids[name] = []


def layer(name, color, add, subtract=()):
    body = make(add[0])
    for item in add[1:]:
        body = body.union(make(item))
    for item in subtract:
        body = body.cut(make(item))
    register(name,color,body.val())


def register(name, color, body):
    if not body.isValid() or body.Volume() <= 0:
        raise ValueError(f'无效 CAD 实体: {name}')
    solids[name].append(body)
    step.add(body,name=f'{name}_{len(meshes)}',color=cq.Color(*[component/255 for component in bytes.fromhex(color)]))
    vertices, triangles = body.tessellate(0.035,0.14)
    mesh = trimesh.Trimesh([point.toTuple() for point in vertices],triangles)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-9))
    if not mesh.is_volume or not mesh.is_watertight:
        raise ValueError(f'检查 CAD 网格离散: {name} {color}')
    physical_meshes.append(mesh)
    display(name,color,mesh)


def display(name, color, mesh):
    mesh.visual.face_colors = [*bytes.fromhex(color),255]
    tag = f'{name}_{len(meshes)}'
    scene.add_geometry(mesh, node_name=tag, geom_name=tag)
    meshes.append([name,color,mesh.vertices.round(5).flatten().tolist(),mesh.faces.flatten().tolist()])
    return mesh


diameter, origin, windows, holes, marks = layout()
thick = dim('chassis.thickness')
height = dim('motor.height')
axis = params.get('bracket.axis_height',[height/2])[0]
radius = dim('wheel.od')/2
span = dim('motor.span')
face = dim('motor.face')
shaft = dim('motor.shaft')
axle = dim('motor.axle')
width = dim('wheel.width')
inset = shaft-dim('wheel.insertion') if 'wheel.insertion' in params else dim('wheel.gap')
track = 2*(face+inset+width/2)
support = dim('caster.height')
silver, steel, brass = 'b6c3cf','748395','dba44d'
part('CHASSIS_01','底盘板',[0,0,0],[0,0,0],None,'基准 · 丝印面 Z=0','chassis.od chassis.thickness chassis.preview')
cuts = [box([(left+right)/2,(low+high)/2,-thick/2],right-left,high-low,thick+2) for left,low,right,high in windows]
interfaces = []
mounts = {'A':(-19.345,-15.565),'B':(19.655,-15.565),'C':(19.655,15.435)}
if not args.base_only and not set(mounts.values()).issubset(holes):
    raise ValueError('找不到 Romeo 三孔组')
for (horizontal,vertical), evidence in holes.items():
    key = {(25.4,9):'bracket.hole',(8.25,52.324):'caster.hole'}.get((abs(horizontal),abs(vertical)), 'chassis.preview')
    if (horizontal,vertical) in mounts.values():
        key = 'chassis.m3_clearance'
    cuts.append(cyl([horizontal,vertical,-thick/2],dim(key),thick+2))
    interfaces.append(dict(xy=[horizontal,vertical],source=evidence,diameter_key=key))
layer('CHASSIS_01','191b20',[cyl([0,0,-thick/2],dim('chassis.od'),thick)],cuts)
display('CHASSIS_01','b4b58a',artwork(marks,origin,interfaces))


def screw(name, parent, horizontal, vertical, motor):
    group = 'bracket' if motor else 'caster'
    length_key = 'fastener.long' if motor else 'fastener.short'
    length = dim(length_key)
    cap = dim('fastener.cap')
    base, direction = (-thick,1) if motor else (0,-1)
    center = [horizontal,vertical,base]
    keys = f'{group}.screw {length_key} fastener.head fastener.cap'
    if motor:
        if args.encoders:
            base -= dim('encoder.pcb')
            center[2] = base
        shank = cyl([horizontal,vertical,base+length/2],dim('bracket.screw'),length)
    else:
        keys += ' caster.tip'
        tip = dim('caster.tip')
        if tip >= length:
            raise ValueError('自攻螺丝尖端长度必须小于头下总长')
        radius = dim('caster.screw')/2
        profile = [(0,0),(radius,0),(radius,tip-length),(0,-length)]
        shank = primitive('turned_z',center,(profile,0,360))
    part(name,'支架螺丝' if motor else '万向轮自攻螺丝',center,[0,0,-direction*42],parent,
         '自下向上' if motor else '自上向下 · 照片推断',keys)
    layer(name,silver,[shank,
                       cyl([horizontal,vertical,base-direction*cap/2],dim('fastener.head'),cap)],
          [box([horizontal,vertical,base-direction*cap],long,short,cap*.8) for long,short in [(2.5,.52),(.52,2.5)]])


encoder_sweeps = {}
motor_sockets = {}
for sign, side, end in [(-1,'L','B'),(1,'R','F')]:
    motor, bracket, wheel, caster = 'MOTOR_'+side,'BRACKET_'+side,'WHEEL_'+side,'CASTER_'+end
    mount = sign*25.4
    station = sign*52.324
    hub = sign*track/2
    for offset in [-1,1]:
        assert (mount,offset*9) in holes and (offset*8.25,station) in holes
        screw('S_M_'+side+str((offset+3)//2),bracket,mount,offset*9,True)
        screw('S_C_'+end+str((offset+3)//2),caster,offset*8.25,station,False)
    gear = dim('motor.gear')
    tail = face-dim('motor.body')
    plug, plug_width, cap = dim('motor.plug'), dim('motor.plug_width'), dim('motor.cap')
    length = dim('motor.body')-gear-plug-cap
    part(motor,'N20 减速电机',[sign*face,0,axis],[0,0,19],bracket,'夹持 · 输出轴沿 X 向外','motor.body motor.span motor.height motor.face motor.gear motor.shaft motor.axle motor.plug motor.plug_width motor.cap')
    layer(motor,silver,[primitive('rounded',[sign*(face-gear-length/2),0,axis],((length,span,height),3.6))])
    layer(motor,'24252a',[primitive('rounded',[sign*(tail+plug+cap/2),0,axis],((cap,span-.2,height),2.8))])
    connector = sign*(tail+plug/2)
    socket_start = len(solids[motor])
    layer(motor,'f6e3b8',[box([connector,0,axis+2],plug,plug_width,7)],
          [box([connector,0,axis+4],plug-1.2,plug_width-1.4,6),box([sign*tail,0,axis+4],2,3,5)])
    layer(motor,brass,[box([connector,offset,axis+2.8],.52,.52,3.6) for offset in (-1.3,1.3)])
    motor_sockets[side] = solids[motor][socket_start:]
    layer(motor,brass,[box([sign*(face-distance),0,axis],.8,span,height) for distance in (.4,gear-.4)]+
          [cyl([sign*(face-gear/2),offset,axis],diam,gear,'x') for offset,diam in [(0,8),(-5,1.4),(5,1.4)]])
    layer(motor,steel,[cyl([sign*(face+shaft/2),0,axis],axle,shaft,'x')])
    wall, boss = dim('bracket.wall'),dim('bracket.boss')
    roof = axis+height/2
    ear = dim('bracket.length')-18
    pieces = [primitive('rounded',[mount,0,(roof+wall)/2],((dim('bracket.width'),span+2*wall,roof+wall),1.35))]
    bores = [box([mount,0,roof/2-.5],dim('bracket.width')+2,span,roof+1)]
    for offset in [-1,1]:
        pieces.append(cyl([mount,offset*9,boss/2],ear,boss))
        bores.append(cyl([mount,offset*9,roof/2],dim('bracket.hole'),2*(roof+wall)))
    part(bracket,'电机压架',[mount,0,0],[0,0,38],'CHASSIS_01','双孔固定 · DXF 孔距 18','bracket.width bracket.length bracket.wall bracket.boss bracket.hole')
    layer(bracket,'e8e5d9',pieces,bores)
    core = dim('wheel.hub')
    disc_end = width-dim('wheel.recess')
    disc_start = disc_end-dim('wheel.disc')
    rim = core/2
    inner = rim-dim('wheel.wall')
    tooth = inner-dim('wheel.cell_depth')
    sleeve = dim('wheel.sleeve')/2
    bore = axle/2+.05
    cells = int(dim('wheel.cells'))
    sector = dim('wheel.cell_width')
    if not (bore<sleeve<tooth<inner<rim and .2<disc_start<disc_end<width):
        raise ValueError('轴套、轮缘或承力盘尺寸无效')
    if cells<2 or cells!=dim('wheel.cells') or sector>=360/cells:
        raise ValueError('码格数量必须为整数，隔齿角宽必须小于节距')
    placement = 'wheel.insertion' if 'wheel.insertion' in params else 'wheel.gap'
    part(wheel,'驱动轮',[hub,0,axis],[sign*35,0,19],motor,'外侧承力盘 · 内缘码格 · 绕 X 演示',
         'wheel.od wheel.width wheel.hub wheel.recess wheel.disc wheel.wall wheel.sleeve wheel.cells wheel.cell_depth wheel.cell_width '+placement)
    half = width/2
    shoulder = [(radius-4,half),(radius-2.6,half-.55),(radius-1.4,half-2),(radius-1.1,half-4),(radius-1.1,0)]
    profile = [(core/2,-half),(core/2,half)]+shoulder+[(rad,-dist) for rad,dist in reversed(shoulder[:-1])]
    rubber = [primitive('turned',[hub,0,axis],(profile,0,360))]
    for row in [-1,1]:
        tread = [(radius-2.5,.35),(radius,.35),(radius-.1,half-4),(radius-.5,half-2.4),
                 (radius-1.5,half-1),(radius-3.6,half-.1),(radius-4,half-1)]
        for angle in range(0,360,18):
            rubber.append(primitive('turned',[hub,0,axis],([(rad,row*dist) for rad,dist in tread],angle+row*1.5,14)))
    layer(wheel,'242429',rubber)
    outline = [(bore,0),(sleeve,0),(sleeve,disc_start),(inner,disc_start),
               (inner,.2),(rim,.2),(rim,disc_end),(bore,disc_end)]
    inside = [sign*(face+inset),0,axis]
    divider = [(tooth,.2),(inner,.2),(inner,disc_start),(tooth,disc_start)]
    def hub_section(path,angle,sweep):
        return primitive('turned',inside,([(rad,dist*sign) for rad,dist in path],angle,sweep))
    layer(wheel,'f5ecd6',[hub_section(outline,0,360)]+[
        hub_section(divider,index*360/cells,sector) for index in range(cells)])
    if args.encoders:
        from encoder import install_sensor
        install_sensor(side,sign,mount,thick,dim,part,layer,box,cyl)
        encoder_sweeps[side] = make(hub_section(divider,0,360)).val()
    ball = dim('caster.ball')
    ear = dim('caster.ear')
    part(caster,'滚珠万向轮',[0,station,-thick],[0,sign*7,-24],'CHASSIS_01','底面固定 · 孔距 16.5','caster.height caster.ball caster.ear caster.hole caster.length caster.width')
    plate = [cyl([0,station,-thick-ear/2],dim('caster.width'),ear)]
    seat = max(ear,dim('fastener.short')-thick-.4)
    plate += [cyl([offset*8.25,station,-thick-seat/2],dim('caster.length')-16.5,seat) for offset in (-1,1)]
    shell = support-ball/2-ear
    plate.append(cyl([0,station,-thick-ear-shell/2-0.6],ball+3,shell+1.2))
    socket = [0,station,-thick-support+ball/2]
    layer(caster,'f1ede1',plate,[cyl([offset*8.25,station,-thick-seat/2],dim('caster.hole'),seat+2) for offset in (-1,1)]+
          [primitive('ball',socket,ball+0.1),box(socket,ball+5,3,shell*1.7),box(socket,3,ball+5,shell*1.7)])
    layer(caster,silver,[primitive('ball',socket,ball)])

def intersects(first, second):
    bounds = first.BoundingBox(),second.BoundingBox()
    return all(min(getattr(item,axis+'max') for item in bounds) > max(getattr(item,axis+'min') for item in bounds)+1e-7 for axis in 'xyz')


def penetration(first, second):
    return sum(left.intersect(right).Volume() for left in first for right in second if intersects(left,right))


mount_report = None
if not args.base_only:
    from romeo import install
    mount_report = install(mounts,dim,part,register,solids,penetration)
contacts = {}
for first, second in combinations(solids,2):
    volume = penetration(solids[first],solids[second])
    if volume > 0.001:
        contacts[first+' / '+second] = round(volume,4)
window = next(bounds for bounds in windows if bounds[0]>30)
report = dict(status='PROVISIONAL',track_mm=track,ground_difference_mm=thick+support+axis-radius,
              motor_tail_gap_mm=round(2*(face-dim('motor.body')),3),
              bracket_pitch_delta_mm=dim('bracket.pitch')-18,caster_pitch_delta_mm=dim('caster.pitch')-16.5,
              motor_base_gap_mm=axis-height/2,shaft_insertion_mm=shaft-inset,
              wheel_clearance_mm=[round(value,3) for value in (abs(hub)-width/2-window[0],window[2]-abs(hub)-width/2,window[3]-radius)],
              axle_exposure_mm=max(0,shaft-inset-disc_end),axle_recess_mm=max(0,disc_end-shaft+inset),
              wheel_cavity_depth_mm=disc_start-.2,cell_tip_radius_mm=tooth,intersections_mm3=contacts)
report['romeo'] = mount_report
if contacts:
    report['status'] = 'INTERFERENCE'
if mount_report:
    socket_top = max(body.BoundingBox().zmax for socket in motor_sockets.values() for body in socket)
    mount_report['motor_socket_to_bare_pcb_mm'] = round(dim('mount.height')-socket_top,3)
    mount_report['motor_socket_overlap_mm3'] = {side:round(penetration(socket,solids['ROMEO_TRIAL']),4) for side,socket in motor_sockets.items()}
if args.encoders:
    report['encoders'] = {}
    for side,sweep in encoder_sweeps.items():
        sensor = solids['ENC_'+side]
        hits = {key:value for key,value in contacts.items() if 'ENC_'+side in key}
        swept = penetration(sensor,[sweep])
        wheel = solids['WHEEL_'+side]
        if hits or swept>.001:
            report['status'] = 'INTERFERENCE'
        for component in sensor:
            for body in wheel:
                if intersects(component,body):
                    common = component.intersect(body)
                    if common.Volume()>.001:
                        vertices,faces = common.tessellate(.035,.14)
                        report.setdefault('collision_overlay',[]).append([side,[point.toTuple() for point in vertices],faces])
        report['encoders'][side] = dict(static_hits_mm3=hits,rib_sweep_overlap_mm3=round(swept,4),
            status='INTERFERENCE' if hits or swept>.001 else 'PROVISIONAL',
            screw_reach_mm=dim('fastener.long')-thick-dim('encoder.pcb'),
            shared_screws=['S_M_'+side+suffix for suffix in ('1','2')],
            cell_sweep_clearance_mm=round(min(sweep.distance(body) for body in sensor),4),
            rib_count_assumed=cells,actual_fit='UNKNOWN',optical_alignment='UNKNOWN')
overlay = report.pop('collision_overlay',[])
record = dict(version='0.3',geometry='CadQuery B-Rep',drawing='V1.1',photo_reference='V1.2',report=report,parts=parts,parameters=params,interfaces=interfaces,windows=windows,dxf_origin=origin.tolist(),dxf_od=diameter)
(OUT/'assembly.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
trimesh.util.concatenate(physical_meshes).export(str(OUT/'MiniQ.stl'))
scene.apply_scale(0.001)
scene.export(str(OUT/'MiniQ.glb'))
step.export(str(OUT/'MiniQ.step'))
print(report)
if (ROOT/'viewer.html').exists():
    if args.encoders:
        report['collision_overlay'] = overlay
    page = (ROOT/'viewer.html').read_text().replace('DATA_HERE',json.dumps([parts,meshes,report],ensure_ascii=False,separators=(',',':')))
    if OUT.parent==ROOT/'out':
        page = page.replace('../vendor/', '../../vendor/')
    (OUT/'index.html').write_text(page)
