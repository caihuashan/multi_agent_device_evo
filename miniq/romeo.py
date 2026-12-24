from itertools import combinations
from math import pi

import cadquery as cq


def block(center, size):
    return cq.Workplane('XY').box(*size).translate(center).val()


def cylinder(horizontal, vertical, bottom, diameter, height):
    return cq.Solid.makeCylinder(diameter/2, height, (horizontal, vertical, bottom))


def install(mounts, dim, part, register, solids, penetration):
    left, low = mounts['A']
    right, high = mounts['C']
    if mounts['B'] != (right, low):
        raise ValueError('中央孔组必须是直角三点')
    pitch = [right-left, high-low]
    factory = [dim('romeo.pitch_x'), dim('romeo.pitch_y')]
    origin_x = left-dim('romeo.edge_x')+(pitch[0]-factory[0])/2
    origin_y = low-dim('romeo.edge_y')+(pitch[1]-factory[1])/2
    height = dim('mount.height')
    pcb = dim('romeo.pcb')
    top = height+pcb
    width, depth = dim('romeo.width'), dim('romeo.depth')
    bore, shaft = dim('romeo.hole'), dim('fastener.nominal')
    head, cap = dim('mount.head'), dim('mount.cap')
    length, outer = dim('mount.length'), dim('mount.od')
    base = dim('chassis.thickness')
    board = 'ROMEO_TRIAL'
    part(board,'Romeo Mini · 改孔试模',[origin_x,origin_y,height],[0,0,45],'CHASSIS_01',
         '三点固定 · 孔距 39 × 31（仅模拟）',
         'romeo.width romeo.depth romeo.pcb romeo.hole romeo.bottom romeo.terminal romeo.usb_height')
    plate = cq.Workplane('XY').box(width,depth,pcb).edges('|Z').fillet(2.5).translate((origin_x+width/2,origin_y+depth/2,height+pcb/2))
    for horizontal,vertical in mounts.values():
        plate = plate.cut(cylinder(horizontal,vertical,height-1,bore,pcb+2))
    register(board,'21232c',plate.val())
    copper,metal,black = 'dcad59','b6c3cf','272832'

    def component(color, horizontal, vertical, bottom, size):
        center = (origin_x+horizontal,origin_y+vertical,bottom+size[2]/2)
        register(board,color,block(center,size))

    component('30323c',8.3,30,top,(16.6,13.4,.8))
    component('c2c3ba',10.4,30,top+.8,(12,12,1.7))
    component(black,2.1,30,top+.8,(4,12,.4))
    usb_height = dim('romeo.usb_height')
    usb_y = origin_y+14.6
    usb_z = top+usb_height/2
    usb = cq.Workplane('XY').box(7.5,9,usb_height).edges('|X').fillet(.9).translate((origin_x+2.75,usb_y,usb_z))
    usb = usb.cut(block((origin_x+1.5,usb_y,usb_z),(7,7.9,usb_height-.8)))
    register(board,metal,usb.val())
    component(black,2.6,14.6,top+usb_height/2-.24,(4.8,6,.48))
    terminal = dim('romeo.terminal')
    for horizontal,vertical,side in [(29.8,32.4,False),(41,17.3,True)]:
        center_x,center_y = origin_x+horizontal,origin_y+vertical
        size = (8.4,20.32,terminal) if side else (20.32,8.4,terminal)
        housing = block((center_x,center_y,top+terminal/2),size)
        for index in range(4):
            offset = (index-1.5)*5.08
            port_x = center_x if side else center_x+offset
            port_y = center_y+offset if side else center_y
            mouth = (port_x+2.5*side,port_y+2.5*(not side),top+3.2)
            housing = housing.cut(block(mouth,(4,3.3,3.5) if side else (3.3,4,3.5)))
            housing = housing.cut(cylinder(port_x,port_y,top+terminal-1.5,3.8,2))
            screw = cylinder(port_x,port_y,top+terminal-1.5,3.45,1.2)
            for long,short in [(2.8,.5),(.5,2.8)]:
                screw = screw.cut(block((port_x,port_y,top+terminal-.3),(long,short,.8)))
            register(board,metal,screw)
        register(board,'79b84a',housing)
    for start,count in [(10.8,3),(21,3),(28.7,3)]:
        for row,color in enumerate([black,'b63b39','346591']):
            component(color,start+2.54*(count-1)/2,2.7+row*2.54,top,(2.54*count,2.5,2.5))
            for index in range(count):
                component(copper,start+index*2.54,2.7+row*2.54,top+2.5,(.62,.62,6))
    for horizontal,vertical in [(37,3.5),(42.5,30)]:
        component(metal,horizontal,vertical,top,(3.5,3,1.5))
        register(board,black,cylinder(origin_x+horizontal,origin_y+vertical,top+1.5,2,.65))
    for horizontal,vertical,breadth in [(14,17,5),(25,21,5),(31,14,3.5),(21,12,3)]:
        component(black,horizontal,vertical,top,(breadth,breadth,1.2))
    bottom = dim('romeo.bottom')
    component('ede6d4',11,17,height-bottom,(6,14,bottom))
    component('545864',24,18,height-bottom,(16,13,bottom))
    component(black,22,5,height-2,(27,7,2))
    overlaps = [[first,second] for (first,left_body),(second,right_body) in combinations(enumerate(solids[board]),2)
                if penetration([left_body],[right_body])>.001]
    tool_hits = {}
    tie_points = {}
    for label,(horizontal,vertical) in mounts.items():
        post = 'POST_'+label
        part(post,'M3 双通柱 '+label,[horizontal,vertical,0],[0,0,16],'CHASSIS_01',
             '上下同轴 · 螺纹简化','mount.height mount.od fastener.nominal mount.pitch')
        pillar = cylinder(horizontal,vertical,0,outer,height).cut(cylinder(horizontal,vertical,-1,shaft,height+2))
        register(post,'e6e2d6',pillar)
        bearing = {}
        for key,level,diameter in [('CHASSIS_01',-base,dim('chassis.m3_clearance')),(board,height,bore)]:
            disk = cylinder(horizontal,vertical,level,outer,.1)
            area = penetration([disk],solids[key][:1])/.1
            bearing[key] = dict(area_mm2=round(area,3),full_ring=abs(area-pi*(outer**2-diameter**2)/4)<.001 and area>0)
        tie_points[label] = dict(xy_mm=[horizontal,vertical],bearing=bearing,pcb_local_mm=[round(horizontal-origin_x,4),round(vertical-origin_y,4)],
                                 axis=[0,0,1],stack=['LOW_'+label,'CHASSIS_01',post,board,'UP_'+label])
        for upper in (False,True):
            name = ('UP_' if upper else 'LOW_')+label
            level = top if upper else -base
            part(name,('上' if upper else '下')+'固定螺丝 '+label,[horizontal,vertical,level],
                 [0,0,65 if upper else -20],post,'M3 × 6 · 盘头候选','fastener.nominal mount.pitch mount.length mount.head mount.cap')
            head_base = level if upper else level-cap
            bolt = cylinder(horizontal,vertical,head_base,head,cap).fuse(
                cylinder(horizontal,vertical,level-length if upper else level,shaft,length))
            for long,short in [(3.4,.65),(.65,3.4)]:
                bolt = bolt.cut(block((horizontal,vertical,level+(cap if upper else -cap)),(long,short,1.4)))
            register(name,metal,bolt)
            tool = cylinder(horizontal,vertical,level if upper else level-40,6,40)
            tool_hits[name] = [key for key in solids if key!=name and penetration([tool],solids[key])>.001]
    plug = block((origin_x-21,usb_y,usb_z),(40,dim('romeo.plug_width'),dim('romeo.plug_height')))
    obstacles = [key for key,objects in solids.items() if key!=board and penetration([plug],objects)>.001]
    wheel_top = max(body.BoundingBox().zmax for body in solids['WHEEL_L'])
    return dict(variant='virtual_pitch_only',factory_pitch_mm=factory,trial_pitch_mm=pitch,
                origin_mm=[round(origin_x,4),round(origin_y,4),height],mounts=tie_points,
                upper_insertion_mm=length-pcb,lower_insertion_mm=length-base,
                tip_gap_mm=height-2*length+pcb+base,
                radial_clearance_mm=[round((hole-shaft)/2,4) for hole in (dim('chassis.m3_clearance'),bore)],
                board_internal_hits=overlaps,tool_d6_hits=tool_hits,usb_path_hits=obstacles,
                usb_wheel_vertical_margin_mm=round(usb_z-dim('romeo.plug_height')/2-wheel_top,3),
                underside_to_bracket_mm=round(height-bottom-max(body.BoundingBox().zmax for body in solids['BRACKET_L']),3),
                actual_fit='UNKNOWN',thread_engagement='UNKNOWN',wiring='NOT_TESTED')
