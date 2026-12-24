import argparse
import csv
import json
import os
import subprocess
import time

import numpy as np


def benchmark(sim):
    results = {}
    net = sim.config['network']
    box = sim.model.body('cargo')
    original_mass,original_inertia = box.mass.copy(),box.inertia.copy()
    wheels = [sim.model.geom(name) for name in WHEELS]
    cases = ['rest','straight','turn','coast','brake','push','offset','heavy','slippery','network','timeout']
    with (OUT/'trace.csv').open('w',newline='') as stream:
        writer = None
        for case in cases:
            pushing = case in ('push','offset','heavy','slippery')
            scale = 6 if case=='heavy' else 1
            box.mass[:] = original_mass*scale
            box.inertia[:] = original_inertia*scale
            for wheel in wheels:
                wheel.friction[0] = .1 if case=='slippery' else sim.config['contact_estimate']['tire']
            mj.mj_setConst(sim.model,sim.data)
            sim.network = net.copy()
            if case=='network':
                sim.network.update(delay_ms=30,jitter_ms=20,loss=.05)
            xy = [.035,.125] if case=='offset' else None if pushing else [.35,.35]
            sim.reset(seed=7,xy=xy)
            sim.step(400)
            initial = sim.truth()
            loads,_ = sim.forces()
            rows = []
            for elapsed in range(0,2000,10):
                if elapsed%net['period_ms']==0:
                    if case=='turn':
                        sim.act(0,1)
                    elif case=='rest':
                        sim.act(0,0)
                    elif case in ('brake','coast') and elapsed>=1000:
                        sim.act(0,0,case)
                    elif case!='timeout' or elapsed<1000:
                        sim.act(.08,0)
                sim.step(10)
                row = dict(case=case,**sim.log())
                observed = sim.observe()
                row.update(camera_ms=observed['camera_ms'],camera_poses=json.dumps(observed['poses']))
                if writer is None:
                    writer = csv.DictWriter(stream,fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
            delta = sim.truth()-initial
            if not np.isfinite(delta).all() or np.any(sim.data.warning.number):
                raise RuntimeError(f'{case}: 物理仿真异常')
            result = dict(car_mm=(delta[0,:2]*1000).round(3).tolist(),yaw_rad=round(delta[0,2],4),
                          cargo_mm=(delta[1,:2]*1000).round(3).tolist(),cargo_yaw_rad=round(delta[1,2],4),
                          final_speed=round(rows[-1]['forward_m_s'],5),mode=sim.mode,lost=sim.lost,stale=sim.stale)
            if case=='rest':
                result['loads_N'] = loads
                result['drive_fraction'] = sum(loads[name] for name in WHEELS)/sum(loads.values())
            if case in ('coast','brake'):
                result['travel_after_release_mm'] = round(1000*(rows[-1]['car_y']-rows[99]['car_y']),3)
            results[case] = result
            print(case,result)
    (OUT/'results.json').write_text(json.dumps(results,indent=2))
    checks = [min(results['rest']['loads_N'].values())>0,results['straight']['car_mm'][1]>100,
              results['turn']['yaw_rad']>1,results['timeout']['mode']=='timeout',
              results['push']['cargo_mm'][1]>0,results['brake']['travel_after_release_mm']<results['coast']['travel_after_release_mm']]
    if not all(checks):
        raise RuntimeError(f'基础行为检查未通过: {checks}')


def render(sim,video):
    from PIL import Image
    camera = sim.camera
    sim.step(400)
    with mj.Renderer(sim.model,height=camera['height'],width=camera['width']) as renderer:
        def frame(name):
            renderer.update_scene(sim.data,camera=name)
            return renderer.render()
        for view in ('overview','phone'):
            Image.fromarray(frame(view)).save(OUT/(view+'.png'))
        if not video:
            return
        command = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',
                   f"{camera['width']}x{camera['height']}",'-r',str(camera['fps']),'-i','-',
                   '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'push.mp4')]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as pipe:
            start = sim.tick
            next_command = 0
            for index in range(4*camera['fps']):
                target = round(index*1000/camera['fps'])
                while sim.tick-start<target:
                    if sim.tick-start==next_command:
                        sim.act(.08 if 500<=next_command<2500 else 0,0)
                        next_command += sim.network['period_ms']
                    sim.step(min(target,next_command)-(sim.tick-start))
                pipe.stdin.write(frame('overview').tobytes())
            pipe.stdin.close()
            if pipe.wait():
                raise RuntimeError('ffmpeg 导出失败')
        Image.fromarray(frame('phone')).save(OUT/'phone_after.png')


def keyboard(sim):
    import glfw
    if not glfw.init():
        raise RuntimeError('键盘模式需要图形桌面和 OpenGL')
    window = glfw.create_window(1280,720,'MiniQ | WASD drive | Space brake | C camera | R reset | Esc quit',None,None)
    if not window:
        glfw.terminate()
        raise RuntimeError('无法创建 GLFW 窗口')
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    scene = mj.MjvScene(sim.model,maxgeom=2000)
    context = mj.MjrContext(sim.model,mj.mjtFontScale.mjFONTSCALE_100)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = sim.model.camera('overview').id
    option,perturb = mj.MjvOption(),mj.MjvPerturb()
    def press(window,key,scancode,action,mods):
        if action!=glfw.PRESS:
            return
        if key==glfw.KEY_C:
            camera.fixedcamid = 1-camera.fixedcamid
        if key==glfw.KEY_R:
            sim.reset()
        if key==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window,True)
    glfw.set_key_callback(window,press)
    def held(key):
        return int(glfw.get_key(window,key)==glfw.PRESS)
    last = time.monotonic()
    budget = 0.
    while not glfw.window_should_close(window):
        glfw.poll_events()
        now = time.monotonic()
        budget += min(.1,now-last)*1000
        last = now
        period = sim.network['period_ms']
        while budget>=1:
            if sim.tick%period==0:
                if held(glfw.KEY_SPACE):
                    sim.act(0,0,'brake')
                else:
                    sim.act(.08*(held(glfw.KEY_W)-held(glfw.KEY_S)),1.5*(held(glfw.KEY_A)-held(glfw.KEY_D)))
            advance = min(int(budget),period-sim.tick%period)
            sim.step(advance)
            budget -= advance
        viewport = mj.MjrRect(0,0,*glfw.get_framebuffer_size(window))
        mj.mjv_updateScene(sim.model,sim.data,option,perturb,camera,mj.mjtCatBit.mjCAT_ALL,scene)
        mj.mjr_render(viewport,scene,context)
        glfw.swap_buffers(window)
    context.free()
    glfw.terminate()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['test','render','video','keyboard'])
    mode = parser.parse_args().mode
    if mode in ('render','video'):
        os.environ.setdefault('MUJOCO_GL','egl')
    from sim import MiniQ, OUT, WHEELS, mj
    robot = MiniQ()
    if mode=='keyboard':
        keyboard(robot)
    elif mode=='test':
        benchmark(robot)
    else:
        render(robot,mode=='video')
