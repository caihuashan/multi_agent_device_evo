from collections import deque
import heapq
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np


OUT = Path(__file__).resolve().parents[1]/'out'/'l1'
WHEELS = ('WHEEL_L','WHEEL_R')
SUPPORTS = (*WHEELS,'CASTER_F','CASTER_B')


class MiniQ:
    def __init__(self):
        self.meta = json.loads((OUT/'model.json').read_text())
        self.config = self.meta['config']
        self.model = mj.MjModel.from_xml_path(str(OUT/'miniq.xml'))
        self.data = mj.MjData(self.model)
        self.drive = self.config['drive']
        self.network = self.config['network'].copy()
        self.camera = self.config['camera']
        self.radius = self.meta['radius']
        self.track = self.meta['track']
        spec = self.config['motor_spec']
        self.stall = spec['stall_kgf_cm']*.0980665
        self.free_speed = spec['rpm']*math.tau/60
        self.voltage_ratio = self.drive['voltage']/spec['voltage']
        self.pulse_angle = math.tau/self.drive['counts_per_rev']
        self.ctrl_ids = [self.model.actuator(name).id for name in WHEELS]
        self.angle_ids = [self.model.joint(name).qposadr[0] for name in WHEELS]
        self.velocity_ids = [self.model.joint(name).dofadr[0] for name in WHEELS]
        self.reset()

    def reset(self,seed=1,xy=None):
        mj.mj_resetData(self.model,self.data)
        if xy is not None:
            self.data.joint('cargo_free').qpos[:2] = xy
        mj.mj_forward(self.model,self.data)
        self.radio,self.vision = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)]
        self.tick = self.seq = self.frame = self.lost = self.stale = 0
        self.received = self.last_ms = -1
        self.pending = []
        self.images = deque()
        self.pose = None
        self.history = deque([(0,np.zeros(2,dtype=int))])
        self.estimate = np.zeros(2)
        self.integral = np.zeros(2)
        self.previous = np.zeros(2)
        self.pwm = np.zeros(2)
        self.command = (0.,0.,'brake')
        self.mode = 'brake'

    def act(self,v,omega,mode='drive'):
        if mode not in ('drive','brake','coast') or not np.isfinite([v,omega]).all():
            raise ValueError('非法运动指令')
        net = self.network
        self.seq += 1
        if self.radio.random()<net['loss']:
            self.lost += 1
            return
        delay = max(0,round(net['delay_ms']+self.radio.uniform(-net['jitter_ms'],net['jitter_ms'])))
        heapq.heappush(self.pending,(self.tick+delay,self.seq,self.tick,(v,omega,mode)))

    def counts(self):
        return np.rint(self.data.qpos[self.angle_ids]/self.pulse_angle).astype(int)

    def _controller(self):
        drive = self.drive
        before = self.mode
        while self.pending and self.pending[0][0]<=self.tick:
            _,seq,sent,command = heapq.heappop(self.pending)
            if seq<=self.received or self.tick-sent>=self.network['timeout_ms']:
                self.stale += 1
                continue
            self.received,self.last_ms,self.command = seq,self.tick,command
        speed,yaw,self.mode = self.command
        if self.last_ms<0 or self.tick-self.last_ms>=self.network['timeout_ms']:
            self.mode = 'timeout'
        if self.tick%drive['sample_ms'] and self.mode==before:
            return
        counts = self.counts()
        while len(self.history)>1 and self.history[1][0]<=self.tick-drive['speed_window_ms']:
            self.history.popleft()
        start,initial = self.history[0]
        if self.tick>start:
            self.estimate = (counts-initial)*self.pulse_angle*1000/(self.tick-start)
            self.history.append((self.tick,counts))
        if self.mode!='drive' or (speed==0 and yaw==0):
            self.integral.fill(0)
            self.previous.fill(0)
            self.pwm.fill(0)
            return
        limit = self.free_speed*self.voltage_ratio
        target = np.clip((speed+np.array([-1,1])*yaw*self.track/2)/self.radius,-limit,limit)
        error = target-self.estimate
        period = drive['sample_ms']/1000
        self.integral = np.clip(self.integral+drive['ki']*period*error,-.35,.35)
        effort = target/limit+drive['kp']*error+self.integral+drive['kd']*(error-self.previous)/period
        self.previous = error
        dead = drive['deadband']
        self.pwm = np.clip(np.sign(effort)*dead+(1-dead)*effort,-1,1)

    def _motor(self):
        dead = self.drive['deadband']
        voltage = self.voltage_ratio*np.sign(self.pwm)*np.maximum(0,abs(self.pwm)-dead)/(1-dead)
        torque = self.stall*(voltage-self.data.qvel[self.velocity_ids]/self.free_speed)
        maximum = self.stall*self.voltage_ratio
        self.data.ctrl[self.ctrl_ids] = 0 if self.mode=='coast' else np.clip(torque,-maximum,maximum)

    def truth(self):
        poses = []
        for name in ('car','cargo'):
            body = self.data.body(name)
            poses.append([*body.xpos[:2],math.atan2(body.xmat[3],body.xmat[0])])
        return np.array(poses)

    def _camera(self):
        camera = self.camera
        if self.tick*camera['fps']>=1000*self.frame:
            self.frame += 1
            if self.vision.random()>=camera['drop']:
                noise = self.vision.normal(size=(2,3))*[camera['noise_m'],camera['noise_m'],camera['noise_rad']]
                self.images.append((self.tick,self.truth()+noise))
        while self.images and self.images[0][0]+camera['delay_ms']<=self.tick:
            self.pose = self.images.popleft()

    def observe(self):
        return dict(time_ms=self.tick,counts=self.counts().tolist(),speed_rad_s=self.estimate.tolist(),
                    mode=self.mode,seq=self.received,pwm=self.pwm.tolist(),
                    camera_ms=None if self.pose is None else self.pose[0],
                    poses=None if self.pose is None else self.pose[1].tolist())

    def step(self,ms=None):
        for _ in range(ms if ms is not None else self.network['period_ms']):
            self._controller()
            self._motor()
            self._camera()
            mj.mj_step(self.model,self.data)
            self.tick += 1
        mj.mj_forward(self.model,self.data)

    def forces(self):
        loads = dict.fromkeys(SUPPORTS,0.)
        pushing = 0.
        wrench = np.zeros(6)
        for index,contact in enumerate(self.data.contact):
            names = {self.model.geom(int(geom)).name for geom in contact.geom}
            mj.mj_contactForce(self.model,self.data,index,wrench)
            if 'floor' in names:
                for name in names.intersection(SUPPORTS):
                    loads[name] += wrench[0]
            elif 'cargo' in names:
                pushing += wrench[0]
        return loads,pushing

    def log(self):
        loads,pushing = self.forces()
        row = dict(ms=self.tick,mode=self.mode,seq=self.received,v_cmd=self.command[0],omega_cmd=self.command[1],
                   cargo_contact_N=pushing,forward_m_s=self.data.qvel[:3]@self.data.body('car').xmat.reshape(3,3)[:,1])
        for name,pose in zip(('car','cargo'),self.truth()):
            for key,value in zip(('x','y','yaw'),pose):
                row[f'{name}_{key}'] = value
        for index,name in enumerate(WHEELS):
            for key,values in [('counts',self.counts()),('pwm',self.pwm),('rad_s',self.data.qvel[self.velocity_ids]),
                               ('est_rad_s',self.estimate),('Nm',self.data.ctrl[self.ctrl_ids])]:
                row[f'{name}_{key}'] = values[index]
        row.update({name+'_N':force for name,force in loads.items()})
        return row
