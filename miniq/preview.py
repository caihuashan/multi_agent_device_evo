import json
import argparse
from pathlib import Path

import numpy as np
import trimesh
from numba import njit
from PIL import Image, ImageDraw, ImageFont


@njit
def raster(image, depth, triangles, colors):
    for index, triangle in enumerate(triangles):
        start, next_point, end = triangle
        side, other = next_point-start, end-start
        determinant = side[0]*other[1]-side[1]*other[0]
        if abs(determinant)<1e-8:
            continue
        for row in range(max(0,int(triangle[:,1].min())),min(len(image),int(triangle[:,1].max())+1)):
            for col in range(max(0,int(triangle[:,0].min())),min(image.shape[1],int(triangle[:,0].max())+1)):
                first = ((col-start[0])*other[1]-(row-start[1])*other[0])/determinant
                second = ((row-start[1])*side[0]-(col-start[0])*side[1])/determinant
                if first>=0 and second>=0 and first+second<=1:
                    distance = start[2]+side[2]*first+other[2]*second
                    if distance>depth[row,col]:
                        image[row,col] = colors[index]
                        depth[row,col] = distance


out = Path(__file__).resolve().parent/'out'
parser = argparse.ArgumentParser()
parser.add_argument('--encoders',action='store_true')
parser.add_argument('--wheel',action='store_true')
parser.add_argument('--post-mm',type=float)
options = parser.parse_args()
encoders = options.encoders
post_view = options.post_mm is not None and not options.wheel
if options.post_mm is not None:
    out = out/f"{'encoder' if encoders else 'romeo'}-{options.post_mm:g}mm"
elif encoders:
    out = out/'encoder'
parts, layers, report = json.loads((out/'index.html').read_text().split('const [parts,meshes,report]=')[1].split(';\n')[0])
canvas = Image.new('RGB',(1600,870),'#f0f4f7')
views = [([.35,-1,1.28],11),([0,0,1],17),([0,-1,0],6)]
if encoders:
    views = [([.24,-.5,-1.4],11),([0,0,-1],23),([.3,-.45,1],17)]
    for side,vertices,faces in report['collision_overlay']:
        layers.append(('HIT_'+side,'ff431c',np.array(vertices).flatten(),np.array(faces).flatten()))
if post_view:
    views = [([.34,-1,.65],11),([0,-1,0],20),([0,0,1],16)]
if options.wheel:
    views = [([-1,-.22,.14],30),([1,-.36,.2],17),([-1,0,0],12)]
for index, (direction, scale) in enumerate(views):
    view = trimesh.unitize(direction)
    right = trimesh.unitize(np.cross([0,0,1],view)) if direction[0] else np.array([1,0,0])
    rotation = np.array([right,np.cross(right,view),view])
    width,height = [(1600,1460),(1380,800),(1380,558)][index]
    pixels = np.full((height,width,3),[240,244,247],np.uint8)
    depth = np.full((height,width),-np.inf)
    for name,color,vertices,faces in layers:
        center = [0,0,11]
        if options.wheel:
            if name!='WHEEL_R' and not (index==2 and name=='ENC_R'):
                continue
            center = parts['WHEEL_R']['anchor_mm']
        elif post_view:
            if name.startswith('HIT_'):
                continue
            if index==1 and not name.startswith(('ROMEO_', 'MOTOR_', 'POST_', 'BRACKET_', 'UP_','CHASSIS_')):
                continue
            if index==2 and not name.startswith(('MOTOR_', 'POST_', 'BRACKET_', 'CHASSIS_', 'S_M_')):
                continue
            center = [0,0,10] if index==1 else [0,0,3]
        elif encoders:
            if name.startswith('HIT_') and index!=2:
                continue
            if index==1 and name not in ('ENC_R','S_M_R1','S_M_R2','CHASSIS_01','BRACKET_R','MOTOR_R'):
                continue
            if index==2 and name not in ('ENC_R','HIT_R'):
                continue
            center = [0,0,0] if index==0 else [27,0,-2]
        elif index==1 and not name.startswith(('ROMEO_', 'UP_')):
            continue
        points = (np.array(vertices).reshape(-1,3)-center)@rotation.T*scale+[width/2,height/2,0]
        triangles = points[np.array(faces).reshape(-1,3)]
        normals,valid = trimesh.triangles.normals(triangles)
        triangles = triangles[valid]
        diffuse = np.abs(normals@trimesh.unitize([.35,.48,1]))
        light = .35+.76*diffuse if options.wheel else .54+.60*diffuse
        if options.wheel and index!=1 and name=='WHEEL_R' and color=='f5ecd6':
            light *= np.clip(.81+triangles[:,:,2].mean(axis=1)/scale*.029,.52,1)
        gloss = 110 if color in ('b6c3cf','748395','dba44d') else 23 if color=='242429' else 0
        highlight = gloss*np.abs(normals@trimesh.unitize([.2,.24,1]))**26
        rgb = np.array(list(bytes.fromhex(color)))
        if name.startswith('HIT_'):
            triangles[:,:,2] += 1000
        raster(pixels,depth,triangles,np.clip(light[:,None]*rgb+highlight[:,None],0,255).astype(np.uint8))
    canvas.paste(Image.fromarray(pixels).resize((width//2,height//2),Image.Resampling.LANCZOS),[(0,106),(850,106),(850,564)][index])
draw = ImageDraw.Draw(canvas)
def label(pos,text,size,color='#20374b'):
    draw.text(pos,text,font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',size,index=2),fill=color)
if post_view:
    label((36,18),f'MiniQ   /   Romeo Mini     {options.post_mm:g} mm 尼龙柱试装',38)
    label((1100,28),'虚拟改孔   /   未含插头与线束',24,'#985717')
elif options.wheel:
    label((36,18),'MiniQ   /   L2     驱动轮结构',38)
    label((1090,28),'轮缘码格尺寸与数量待测   /   mm',24,'#985717')
else:
    label((36,18),'MiniQ   /   L2     SEN0116 双轮编码器试装' if encoders else 'MiniQ   /   L2     Romeo Mini 三点试装    V0.3',38)
    label((1090,28),f'{len(parts)} 个实例     ·     虚拟改孔     /     mm',24,'#985717')
draw.line((30,90,1570,90),fill='#b2c5cd',width=2)
if post_view:
    label((38,122),'01   整车轴测',24)
    draw.rectangle((850,106,1540,152),fill='#f0f4f7')
    label((855,111),'02   板下侧视 · 隐藏车轮与底部附件',22)
    label((855,518),'03   移去主板俯视 · 中间两个浅色插座朝上',22)
    label((38,803),f"插座顶到裸 PCB：{report['romeo']['motor_socket_to_bare_pcb_mm']:.1f} mm   /   未扣除板底元件",22,'#a43a1b')
elif options.wheel:
    label((38,110),'01   内侧 · 中心轴套与轮缘码格',24)
    label((847,110),'02   外侧 · 承力盘',24)
    label((847,515),'03   内侧正视'+(' · SEN0116 相对位置' if encoders else ''),24)
    label((38,803),f"内腔深度 {report['wheel_cavity_depth_mm']:.1f}    /    齿顶半径 {report['cell_tip_radius_mm']:.1f}    /    试模值",22)
elif encoders:
    label((38,122),'01   底面 · 双侧试装',24)
    draw.rectangle((845,98,1090,135),fill='#f0f4f7')
    label((847,98),'02   右侧 · 隐藏车轮',22)
    label((847,531),'03   右侧 · 红色为与轮毂重叠的实体区域' if report['collision_overlay'] else '03   右侧 · 编码器探头面（光学对准待核）',22,'#a43a1b')
    label((38,803),'共用压架孔位是假设   /   外形待实测   /   非加工图',22)
else:
    label((38,122),'01   轴测',24)
    label((847,122),'02   主控',24)
    label((847,531),'03   侧面',24)
    label((38,803),f"轮距估算 {report['track_mm']:.1f}    /    支撑与轮底高度差 {report['ground_difference_mm']:.1f}    /    非加工图",22)
canvas.save(out/('wheel.png' if options.wheel else 'preview.png'))
