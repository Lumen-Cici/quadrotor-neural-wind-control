"""统一仿真物理与判定。坐标和角度列为 x,y,z,偏航度,仰角度。"""
from pathlib import Path
import numpy as np
import mujoco as mj

DT = .004
TS = .02
START = np.array([0.,0.,1.5])
UP = np.array([0.,0.,1.])
ROOT = Path(__file__).resolve().parent
MIXER = np.array([[1.,1.,1.,1.],[.17,-.17,-.17,.17],[-.17,-.17,.17,.17],[.018,-.018,.018,-.018]])
MIXER_INV = np.linalg.inv(MIXER)

def axes(g):
    y,p=np.deg2rad(np.asarray(g)[...,3:5]).T
    n=np.stack([np.cos(p)*np.cos(y), np.cos(p)*np.sin(y), np.sin(p)],-1)
    t=np.stack([-np.sin(y), np.cos(y), np.zeros_like(y)],-1)
    return n,t,np.cross(n,t)

def unit(x):
    return x/max(np.linalg.norm(x),1e-12)

def _fmt(a):
    return ' '.join(f'{x:.9g}' for x in a)

def model_xml(gates):
    objects=[]
    for j,gate in enumerate(gates):
        n,t,u=axes(gate)
        c=gate[:3]
        color="0.09 0.51 0.87 1" if j%2==0 else "1 0.39 0.10 1"
        if len(gates)==12:
            pts=[c+.94*(t*np.cos(a)+u*np.sin(a)) for a in np.linspace(0,2*np.pi,49)]
            for i,(a,b) in enumerate(zip(pts,pts[1:])):
                objects.append(f'<geom name="gate_{j+1}_{i}" type="capsule" size=".04" fromto="{_fmt(np.r_[a,b])}" rgba="{color}"/>')
        else:
            for i,(l,z,w,h) in enumerate([(-1.06,0,.06,1.02),(1.06,0,.06,1.02),(0,-.96,1.,.06),(0,.96,1.,.06)]):
                objects.append(f'<geom name="gate_{j+1}_{i}" type="box" pos="{_fmt(c+l*t+z*u)}" size=".04 {w} {h}" xyaxes="{_fmt(np.r_[n,t])}" rgba="{color}"/>')
    rotors = []
    for x in [-.105, .105]:
        for y in [-.105, .105]:
            rotors.append(f'<geom class="visual" type="capsule" size=".013" '
                          f'fromto="0 0 0 {x} {y} .018" rgba=".38 .44 .50 1"/>')
            rotors.append(f'<geom class="visual" type="cylinder" size=".04 .007" '
                          f'pos="{x} {y} .025" rgba=".20 .27 .32 1"/>')
    return (
        '<mujoco model="quadrotor_race">'
        f'<option timestep="{DT}" gravity="0 0 -9.81" integrator="RK4"/>'
        '<default><default class="visual"><geom contype="0" conaffinity="0" '
        'group="2" mass="0"/></default></default>'
        '<visual><quality offsamples="0"/><global offwidth="1280" offheight="720" azimuth="118" elevation="-31"/>'
        '<headlight ambient=".44 .44 .44" diffuse=".53 .53 .53" specular=".10 .10 .10"/>'
        '<map znear=".001" zfar="4"/></visual>'
        '<statistic center="15 4 2" extent="23"/>'
        '<asset><texture name="sky" type="skybox" builtin="gradient" width="256" height="1536" '
        'rgb1=".47 .66 .85" rgb2=".93 .96 .98"/>'
        '<texture name="tiles" type="2d" builtin="checker" width="256" '
        'height="256" rgb1=".87 .89 .91" rgb2=".80 .84 .87"/>'
        '<material name="floor" texture="tiles" texrepeat=".4 .4" '
        'texuniform="true" reflectance="0" specular="0"/></asset>'
        '<worldbody><light directional="true" pos="8 -8 15" dir=".3 .3 -1" '
        'diffuse=".55 .55 .55" specular=".12 .12 .12" castshadow="false"/>'
        '<geom name="floor" type="plane" size="100 100 .1" material="floor"/>'
        + "".join(objects) +
        '<body name="drone" pos="0 0 1.5"><freejoint/>'
        '<inertial pos="0 0 0" mass="1" diaginertia=".013 .013 .023"/>'
        '<geom name="body_contact" type="sphere" size=".19" rgba="0 0 0 0" group="3"/>'
        '<geom class="visual" type="ellipsoid" size=".085 .060 .040" '
        'rgba=".88 .91 .90 1"/>'
        + "".join(rotors) + '</body></worldbody></mujoco>'
    )



def attitude(data, a):
    rotation=data.xmat[1].reshape(3,3)
    force=np.clip(np.asarray(a,float),[-7,-7,-5],[7,7,7])+9.81*UP
    if force.shape!=(3,) or not np.isfinite(force).all():
        raise ValueError('Invalid control command')
    z_axis = unit(force)
    y_axis = unit(np.cross(z_axis, [1., 0., 0.]))
    desired = np.column_stack((np.cross(y_axis, z_axis), y_axis, z_axis))
    skew = .5*(desired.T@rotation - rotation.T@desired)
    error = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    torque = -np.array([.85, .85, .50])*error - np.array([.18, .18, .17])*data.qvel[3:]
    command = np.r_[max(0., np.dot(force, rotation[:, 2])), torque]
    rotors = np.clip(MIXER_INV@command, 0., 5.5)
    return MIXER@rotors



class Judge:
    def __init__(self,gates):
        self.c=gates[:,:3]
        self.n,self.t,self.u=axes(gates)
        self.rect=len(gates)==16
    def step(self,p,q,g,t,contact=False,limit=90.):
        if contact:
            return "collision",t+DT,g
        before=np.einsum('ij,ij->i',p-self.c,self.n)
        after=np.einsum('ij,ij->i',q-self.c,self.n)
        valid=[]
        for j in np.flatnonzero((before<0)!=(after<0)):
            s=before[j]/(before[j]-after[j])
            d=p+s*(q-p)-self.c[j]
            clear=(abs(d@self.t[j])<=.81 and abs(d@self.u[j])<=.71) if self.rect else np.linalg.norm(d)<=.71
            if clear and t+s*DT<=limit+1.e-10:
                kind="wrong_way" if after[j]<before[j] else ("pass" if j==g else "out_of_order")
                valid.append((t+s*DT,kind,int(j)))
        if valid:
            time,kind,j=min(valid)
            return kind,float(time),j
        if t+DT>=limit-1e-10:
            return 'timeout',limit,g
        return None
