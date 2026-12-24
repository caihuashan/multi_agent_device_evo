import mujoco as mj
import numpy as np

from .design import CAT, ROOT
from .parcels import sample, surfaces


PACKAGING = ('carton', 'mailer')


def numbers(values):
    return ' '.join(f'{value:.10g}' for value in values)


def board_mesh():
    outline = [(0, .59), (.15, .55), (.15, 0), (.85, 0), (.85, .55), (1, .59),
               (1, .73), (.75, 1), (.25, 1), (0, .73)]
    vertices = [0, 0, .0006, 0, 0, -.0006]
    uv = [.5, .5, .5, .5]
    faces = []
    for index, (across, along) in enumerate(outline):
        vertices.extend([.083 * (along - .5), .078 * (across - .5), .0006])
        uv.extend([across, along])
        start = index + 2
        end = 2 + (index + 1) % len(outline)
        faces.extend([0, end, start, 1, start, end])
    return f'<mesh name="pcb" vertex="{numbers(vertices)}" texcoord="{numbers(uv)}" face="{numbers(faces)}"/>'


def mailer_mesh(parcel):
    vertices, uv = surfaces(parcel)
    rows, cols = uv.shape[:2]
    hull = ''
    if parcel.profile != 'standard':
        points = vertices[:, ::4, ::4, :]
        hull = f'<mesh name="hull" vertex="{numbers(points.flat)}"/>'
    indices = np.arange(rows*cols).reshape(rows, cols)
    count = indices.size
    faces = []
    for start in indices[:-1, :-1].flat:
        right, up, corner = start+1, start+cols, start+cols+1
        faces.extend([start, right, corner, start, corner, up,
                      count+start, count+corner, count+right, count+start, count+up, count+corner])
    rim = np.concatenate((indices[0, :-1], indices[:-1, -1], indices[-1, :0:-1], indices[:0:-1, 0]))
    for start, end in zip(rim, np.roll(rim, -1)):
        faces.extend([start, count+start, end, end, count+start, count+end])
    return f'''{hull}<mesh name="pouch" vertex="{numbers(vertices.flat)}"
                texcoord="{numbers(np.stack((uv, uv)).flat)}" face="{numbers(faces)}"/>'''


def floor_supports(half_x, half_y, half_z):
    radius = .003
    supports = []
    for forward in (-.4, .4):
        for side in (-.4, .4):
            pos = numbers([forward*half_x, side*half_y, radius-half_z])
            supports.append(f'''<geom name="support{len(supports)}" type="sphere" size="{radius}" pos="{pos}"
                              mass="0" contype="0" conaffinity="2" friction=".3" rgba="0 0 0 0"/>''')
    return ''.join(supports)


def bracket_xml(index, part):
    spec = CAT['strength_policy']['mount']
    kit = spec['kits'][part['mount']]
    top = spec['anchor_z_mm']
    bottom = (part['center'][2]-part['size'][2]/2 if part['wall_mm'] is not None
              else kit['rows_z_mm'][0]-kit['washer_mm']/2)
    width = spec['bracket_width_mm']
    thick = kit['bracket_mm']
    length = 40-spec['anchor_x_mm']+width/2
    height = top-bottom
    legs = [('base', 40-length/2, top+thick/2, length, thick, length),
            ('front', 40-thick/2, top-height/2, thick, height, height)]
    for side in (-1, 1):
        for name, forward, vertical, depth, rise, span in legs:
            mass = kit['mass_g'] * span / (2 * (height+length))
            pos = numbers(np.array([forward, side*spec['half_spacing_mm'], vertical-22])/1000)
            size = numbers(np.array([depth, width, rise])/2000)
            yield f'''<geom name="mount{index}_{side}_{name}" type="box" pos="{pos}" size="{size}"
                      mass="{mass/1000}" contype="0" conaffinity="0" rgba=".52 .53 .54 1"/>'''


def tool_xml(index, parts):
    output = []
    for number, part in enumerate(parts):
        pos = part['center'] / 1000 - [0, 0, .022]
        half = part['size'] / 2000
        color = numbers(CAT['materials'][part['kind']]['rgb'])
        geometry = f'type="box" size="{numbers(half)}" euler="0 0 {part["yaw"]}" pos="{numbers(pos)}"'
        if part['kind'] == 'al6061':
            delta = np.r_[part['axes'][1], 0] * half[1]
            geometry = f'type="cylinder" size="{half[0]}" fromto="{numbers(pos-delta)} {numbers(pos+delta)}"'
        mass = part['mass_g']
        if 'mount' in part:
            mass -= CAT['strength_policy']['mount']['kits'][part['mount']]['mass_g']
            output.extend(bracket_xml(index, part))
        if part['sensor']:
            sensor = CAT['sensor']
            mass -= sensor['estimated_g']
            center = part['sensor_center']/1000 - [0, 0, .022]
            axis = np.r_[part['axes'][0], 0]
            output.append(f'''<geom name="fsr{index}" type="cylinder" pos="{numbers(center)}" zaxis="{numbers(axis)}"
              size="{sensor['diameter_mm']/2000} {sensor['thickness_mm']/2000}" mass="{sensor['estimated_g']/1000}" friction=".55" rgba=".21 .22 .2 1"/>''')
        output.append(f'<geom name="pad{index}_{number}" {geometry} mass="{mass/1000}" friction=".55" rgba="{color} 1"/>')
    return ''.join(output)


def car_xml(index, parts, start):
    base = CAT['base']
    drive = base['unmeasured']
    radius = drive['wheel_radius_mm'] / 1000
    mass = (base['bare_g'] + drive['battery_and_controller_g'] - 2 * drive['wheel_g'] - drive['support_g']) / 1000
    wheels, motors = [], []
    for side in (-1, 1):
        name = f'w{index}_{side}'
        wheels.append(f'''<body pos="0 {side * drive['track_mm']/2000} 0">
          <joint name="{name}" axis="0 1 0" damping=".0001"/>
          <geom type="cylinder" size="{radius} .005" mass="{drive['wheel_g']/1000}" euler="-90 0 0" friction=".9" rgba=".095 .09 .085 1"/>
        </body>''')
        limit = drive['torque_limit_nm']
        motors.append(f'<velocity joint="{name}" kv="{drive["velocity_gain"]}" forcerange="-{limit} {limit}"/>')
    body = f'''<body name="bot{index}" pos="{start} {(-.055,.055)[index]} {radius}"><freejoint/>
      <geom type="box" size=".04 .028 .009" pos="0 0 .008" mass="{mass}" rgba=".075 .07 .06 1"/>
      <geom type="mesh" mesh="pcb" material="board" pos="0 0 .018" mass="0" contype="0" conaffinity="0"/>
      <geom type="sphere" size=".006" pos="-.034 0 -.016" mass="{drive['support_g']/1000}" friction=".03"/>
      {tool_xml(index, parts)}{''.join(wheels)}</body>'''
    return body, ''.join(motors)


def build(camera, assemblies, task, packaging='carton', parcel=None, mass_g=None):
    if packaging not in PACKAGING:
        raise ValueError(f'Unknown packaging: {packaging}')
    cylinder = task == 'cylinder'
    offset = task == 'offset'
    load_x = -.25
    half_x = .065 if cylinder else .05
    half_z = .045 if cylinder else .02
    half_y = .14 if offset else .1
    shape = 'type="cylinder" size=".065 .045"' if cylinder else f'type="box" size=".05 {half_y} .02"'
    pouch = packaging == 'mailer' and not cylinder
    if parcel is not None and not pouch:
        raise ValueError('Parcel parameters require a non-cylindrical mailer')
    if pouch and parcel is None:
        parcel = sample(task, 'standard', 42)
    mass = .1
    ballast_y = .09 if offset else 0
    ballast_x = 0
    supports = ''
    if parcel is not None and parcel.profile != 'standard':
        half_x = parcel.width_mm / 2000
        half_z = parcel.center_thickness_mm / 2000
        mass = parcel.mass_g / 1000
        shape = 'type="mesh" mesh="hull" contype="4" conaffinity="1"'
        supports = floor_supports(half_x, parcel.length_mm/2000, half_z)
        ballast_x = parcel.content_offset_mm[0] / 1000
        ballast_y += parcel.content_offset_mm[1] / 1000
    if mass_g is not None:
        if not 0 < mass_g <= 1000:
            raise ValueError('Expected parcel mass in (0, 1000] grams')
        mass = mass_g / 1000
    surface = 'rgba="0 0 0 0"' if pouch else 'material="wrap"'
    shell = '<geom type="mesh" mesh="pouch" material="wrap" mass="0" contype="0" conaffinity="0"/>' if pouch else ''
    ballast = ''
    if ballast_x or ballast_y:
        ballast = f'''<geom name="ballast" type="box" pos="{ballast_x} {ballast_y} 0" size=".032 .028 .014"
                       mass="{.3*mass}" contype="0" conaffinity="0" rgba="0 0 0 0"/>'''
        mass *= .7
    walls = ''
    if task == 'corridor':
        walls = ''.join(f'<geom name="wall{side}" type="box" size=".1 .022 .03" pos="0 {side*.129} .03" rgba=".55 .54 .52 1"/>' for side in (-1, 1))
    reach = max(part['center'][0] + abs(part['axes'][:, 0]) @ part['size'][:2] / 2 for parts in assemblies for part in parts)
    for parts in assemblies:
        for part in parts:
            if part['sensor']:
                extent = abs(part['axes'][:, 0]) @ [CAT['sensor']['thickness_mm'], CAT['sensor']['diameter_mm']]
                reach = max(reach, part['sensor_center'][0] + extent/2)
    start = load_x - half_x - .02 - reach / 1000
    cars, motors = zip(*(car_xml(index, parts, start) for index, parts in enumerate(assemblies)))
    width, height = camera['render_px']
    xml = f'''<mujoco>
      <option timestep=".001" integrator="implicitfast" cone="elliptic"/>
      <visual><global offwidth="{width}" offheight="{height}"/><quality offsamples="4" shadowsize="4096"/></visual>
      <asset>
        <texture type="2d" name="photo" file="maqueen.png"/>
        <texture type="{'2d' if pouch else 'cube'}" name="parcel" file="package.png"/>
        {mailer_mesh(parcel) if pouch else ''}
        <material name="wrap" texture="parcel" specular="{.35 if packaging == 'mailer' else .04}" shininess=".3"/>
        <material name="board" texture="photo" specular=".06"/>
        {board_mesh()}
      </asset>
      <worldbody>
        <light pos="-.5 -.25 1.7" dir=".28 .12 -1" diffuse=".46 .46 .46" ambient=".15 .15 .15"/>
        <camera name="overhead" pos="0 0 {CAT['overhead']['height_m']}" fovy="{camera['fov_deg'][1]}"/>
        <geom name="floor" type="plane" contype="2" conaffinity="1" size="0 0 .02" friction=".02" rgba=".74 .71 .66 1"/>
        {walls}
        <body name="load" pos="{load_x} {0.004 if cylinder else 0} {half_z}"><freejoint/>
          <geom name="cargo" {shape} mass="{mass}" friction=".3" {surface}/>{ballast}{shell}{supports}
        </body>
        {''.join(cars)}
      </worldbody><actuator>{''.join(motors)}</actuator></mujoco>'''
    assets = ROOT / 'assets'
    return mj.MjModel.from_xml_string(xml, assets={
        'maqueen.png': (assets / 'maqueen.png').read_bytes(),
        'package.png': (assets / f'{packaging}.png').read_bytes(),
    })
