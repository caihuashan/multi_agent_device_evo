import mujoco as mj
import numpy as np

from .design import CAT, ROOT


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


def build(camera, assemblies, task, packaging='carton'):
    if packaging not in PACKAGING:
        raise ValueError(f'Unknown packaging: {packaging}')
    cylinder = task == 'cylinder'
    offset = task == 'offset'
    load_x = -.25
    half_x = .065 if cylinder else .05
    half_z = .045 if cylinder else .02
    shape = 'type="cylinder" size=".065 .045"' if cylinder else f'type="box" size=".05 {0.14 if offset else 0.1} .02"'
    ballast = '<geom name="ballast" type="box" pos="0 .09 0" size=".032 .028 .014" mass=".03" contype="0" conaffinity="0" rgba=".52 .35 .21 1"/>' if offset else ''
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
      <visual><global offwidth="{width}" offheight="{height}"/><quality offsamples="2" shadowsize="1024"/></visual>
      <asset>
        <texture type="2d" name="photo" file="maqueen.png"/>
        <texture type="cube" name="parcel" file="package.png"/>
        <material name="wrap" texture="parcel" specular="{.35 if packaging == 'mailer' else .04}" shininess=".3"/>
        <material name="board" texture="photo" specular=".06"/>
        {board_mesh()}
      </asset>
      <worldbody>
        <light pos="-.5 -.25 1.7" dir=".28 .12 -1" diffuse=".46 .46 .46" ambient=".15 .15 .15"/>
        <camera name="overhead" pos="0 0 {CAT['overhead']['height_m']}" fovy="{camera['fov_deg'][1]}"/>
        <geom name="floor" type="plane" size="0 0 .02" friction=".02" rgba=".74 .71 .66 1"/>
        {walls}
        <body name="load" pos="{load_x} {0.004 if cylinder else 0} {half_z}"><freejoint/>
          <geom name="cargo" {shape} mass="{.07 if offset else .1}" friction=".3" material="wrap"/>{ballast}
        </body>
        {''.join(cars)}
      </worldbody><actuator>{''.join(motors)}</actuator></mujoco>'''
    assets = ROOT / 'assets'
    return mj.MjModel.from_xml_string(xml, assets={
        'maqueen.png': (assets / 'maqueen.png').read_bytes(),
        'package.png': (assets / f'{packaging}.png').read_bytes(),
    })
