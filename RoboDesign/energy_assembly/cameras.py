import math
from contextlib import contextmanager

import mujoco as mj


WIDTH, HEIGHT, FPS = 160, 90, 5


def module(name, usd, thickness, focal, aperture, horizontal, vertical, focus):
    focal_px = HEIGHT / (2 * math.tan(math.radians(vertical / 2)))
    return dict(name='Raspberry Pi Camera Module 3'+name, sensor='Sony IMX708',
                size_mm=[25, 24, thickness], mass_g=4, usd=usd, cny=7*usd,
                native_px=[4608, 2592], pixel_um=1.4, focal_mm=focal, f_number=aperture,
                min_focus_mm=focus, fov_deg=[horizontal, vertical],
                simulation=dict(resolution=[WIDTH, HEIGHT], fps=FPS, format='RGB8',
                                K=[[focal_px, 0, (WIDTH-1)/2], [0, focal_px, (HEIGHT-1)/2], [0, 0, 1]],
                                distortion=[0, 0, 0, 0, 0],
                                fov_deg=[math.degrees(2*math.atan(WIDTH/(2*focal_px))), vertical]))


CAMERAS = {'imx708': module('', 25, 11.5, 4.74, 1.8, 66, 41, 100),
           'imx708_wide': module(' Wide', 35, 12.4, 2.75, 2.2, 102, 67, 50)}


@contextmanager
def onboard(model, cameras):
    if not cameras:
        yield None
        return
    model.vis.map.znear = .001 / model.stat.extent
    model.vis.quality.offsamples = 0
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        def capture(data):
            frames = {}
            for name, key in cameras.items():
                renderer.update_scene(data, camera='onboard_'+name, scene_option=options)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                frames[name] = dict(model=key, time=data.time, rgb=renderer.render().tobytes().hex(),
                                    **CAMERAS[key]['simulation'])
            return frames
        yield capture
