"""赛后回放。只读已有记录，不重跑仿真。
python replay.py --results practice --run demo --output demo.mp4
python replay.py --results experiments --output compare.mp4
python replay.py --author "Author" --output demo_replay.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from functools import lru_cache

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from arena import model_xml

W,H,FPS=1280,720,25
VW,VH=868,504
INK="#0c1b2c"
CARD="#142a41"
CARD2="#1c354e"
TEXT="#f8fbff"
MUTED="#afc3d7"
ACC="#83c6ff"
ORNG="#ffc66b"
FAIL="#ffa880"
BEST="#245487"
DEEP="#0a253a"
IDENTITY=np.eye(3).ravel()
ZERO=np.zeros(3)

@lru_cache(maxsize=80)
def font(size,strong=False,num=False):
    windir=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    normal=[os.environ.get("RACE_FONT"),windir/("msyhbd.ttc" if strong else "msyh.ttc"),
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-"+("Bold" if strong else "Regular")+".ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",windir/"simhei.ttf"]
    numeric=[windir/"bahnschrift.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in (numeric if num else [])+normal:
        if p and Path(p).is_file():
            return ImageFont.truetype(str(p), size)
    raise SystemExit("未找到中文字体，请设置 RACE_FONT 为可用的中文字体文件全路径。")

@lru_cache(maxsize=4096)
def glyphs(txt,size,c,b,num,a,maxw):
    fn=font(size,b,num)
    if maxw:
        while size>11 and fn.getlength(txt)>maxw:
            size-=1
            fn=font(size,b,num)
    l,u,r,v=fn.getbbox(txt,anchor=a)
    img=Image.new("RGBA",(max(1,r-l+2),max(1,v-u+2)))
    ImageDraw.Draw(img).text((-l+1,-u+1),txt,font=fn,fill=c,anchor=a)
    return img,l-1,u-1

def tx(d,p,s,size=20,c=TEXT,b=False,num=False,a="lm",maxw=None):
    txt=str(s)
    if not txt:return
    img,x,y=glyphs(txt,size,c,b,num,a,maxw)
    d.bitmap((int(p[0])+x,int(p[1])+y),img,fill=c)

@lru_cache(maxsize=128)
def wrap(s,w,size,b):
    fn=font(size,b)
    import re
    lines=[]
    current=""
    for ch in re.findall(r"\n|[A-Za-z]*[0-9]+(?:[./][0-9]+)*(?: (?:m/s|m|cm|s|ms))?|[A-Za-z]+|.",str(s)):
        if ch=="\n" or (current and fn.getlength(current+ch)>w):
            if ch in "，。、）" and current:current,ch=current[:-1],current[-1:]+ch
            if current.endswith("（"):current,ch=current[:-1],current[-1:]+ch
            lines.append(current.strip())
            current=""
        if ch!="\n":current+=ch
    if current:lines.append(current.strip())
    return lines

def block(d,xy,s,w,size=19,c=TEXT,b=False,dy=None,maxheight=138):
    x,y=xy; dy=dy or size+10
    # 长说明自动缩小字号，避免覆盖下方仪表。
    lines=wrap(s,w,size,b)
    while len(lines)*dy>maxheight and size>13:
        size-=1
        dy=size+6
        lines=wrap(s,w,size,b)
    limit=maxheight//dy
    if len(lines)>limit:
        lines=lines[:limit]
        lines[-1]=lines[-1].rstrip()[:-1]+"…"
    for line in lines:
        tx(d,(x,y),line,size,c,b,maxw=w)
        y+=dy
    return y

def panel(d,xy,c=CARD,r=8):
    d.rounded_rectangle(xy,radius=r,fill=c)

def status(x):
    return {"finish":"完赛","collision":"碰撞","wrong_way":"逆穿","wrong_order":"错门","out_of_order":"错门",
            "timeout":"超时","miss":"漏门","ground":"触地","contact":"碰撞"}.get(str(x),str(x))

def normalize(v):
    return v/max(np.linalg.norm(v),1e-9)

def knots(values,times,query):
    return np.column_stack([np.interp(query,times,col) for col in values.T])

def logdata(root,name):
    path=root/"trajectories"/(name+".npz")
    if not path.is_file():
        raise SystemExit(f"缺少 {path}，请在原始记录目录回放。")
    return np.load(path,allow_pickle=False)


def aligned_prediction(values,h):
    """把第 k 拍发出的预测放在第 k+h 行真值所在的时刻。"""
    out=np.full_like(values,np.nan,dtype=float)
    if h>0 and len(values)>16+h:
        out[16+h:]=values[16:-h]
    return out


class Flight:
    def __init__(self,root,row,rid=""):
        self.rid=rid
        self.row=row
        self.name=row["name"]
        with logdata(root,self.name) as x:
            for key in ["time","qpos","target","gates","velocity","passes","wind","d_true","d_hat",
                        "ref","comp","final_qpos"]:
                if key in x:setattr(self,key,x[key])
        if not hasattr(self,"time") or not len(self.time):
            raise SystemExit(self.name+" 缺少有效轨迹，无法生成回放。")
        self.tmax=float(row["time_s"])
        self.n=len(self.gates)
        self.target=np.clip(np.asarray(self.target,dtype=int),0,self.n-1)
        self.pos=self.qpos[:,:3]
        self.speeds=np.linalg.norm(self.velocity,axis=1)
        missing=np.full_like(self.pos,np.nan,dtype=float)
        self.ref=getattr(self,"ref",missing)
        self.wind=getattr(self,"wind",missing)
        self.d_true=getattr(self,"d_true",missing)
        self.d_hat=getattr(self,"d_hat",missing)
        self.comp=getattr(self,"comp",missing)
        self.wind_max=limit(np.linalg.norm(self.wind[:,:2],axis=1))
        self.true_norm=np.linalg.norm(self.d_true,axis=1)
        self.horizon=int(row["horizon"])
        self.aligned=aligned_prediction(self.d_hat,self.horizon)
        self.hat_norm=np.linalg.norm(self.aligned,axis=1)
        self.dist_max=limit(self.true_norm,self.hat_norm)
        self.err=np.linalg.norm(self.pos-self.ref,axis=1)
        self.height=self.pos[:,2]
        self.azimuth=self.smooth_yaw()
        self._model=None
        self._data=None

    def smooth_yaw(self):
        t=self.time
        dp=knots(self.pos,t,t+.68)-knots(self.pos,t,t-.31)
        valid=np.flatnonzero(np.linalg.norm(dp[:,:2],axis=1)>.08)
        if not len(valid):return np.full_like(t,float(self.gates[0,3]))
        a=np.interp(t,t[valid],np.unwrap(np.arctan2(dp[valid,1],dp[valid,0])))
        k=np.hanning(35); k/=k.sum()
        return np.rad2deg(np.convolve(np.pad(a,(17,17),mode="edge"),k,mode="valid"))

    def index(self,t):
        # 仪表显示最近一次已执行的控制步，避免提前显示下一帧测量。
        return max(0,int(np.searchsorted(self.time,t+1e-8,side="right"))-1)

    def phy(self):
        if self._model is None:
            self._model=mj.MjModel.from_xml_string(model_xml(self.gates))
            self._model.vis.global_.offwidth=VW
            self._model.vis.global_.offheight=VH
            self._model.vis.quality.offsamples=2
            self._model.vis.quality.numslices=13
            self._model.vis.quality.numstacks=8
            self._data=mj.MjData(self._model)
        return self._model,self._data

    def sample(self,t):
        j=self.index(t)
        i=min(len(self.time)-1,j+1)
        w=float(np.clip((t-self.time[j])/max(1e-6,self.time[i]-self.time[j]),0,1))
        q0,q1=self.qpos[j],self.qpos[i].copy()
        if t>self.time[-1] and hasattr(self,"final_qpos"):
            q0,q1=self.qpos[-1],self.final_qpos.copy()
            w=float(np.clip((t-self.time[-1])/max(1e-6,self.tmax-self.time[-1]),0,1))
        if q0[3:]@q1[3:]<0:q1[3:]*=-1
        state=(1-w)*q0+w*q1
        state[3:]=normalize(state[3:])
        return state,j

    def section(self,gate,pre,post):
        where=np.flatnonzero(self.target==gate-1)
        if not len(where):
            raise SystemExit(f"{self.name} 没有以 G{gate:02d} 为目标的记录，请调整 notes 中的 gate。")
        if not (pre>=0 and post>=0 and pre+post>0):
            raise SystemExit("pre 和 post 应为非负秒数，且不能同时为零。")
        end0=self.passes[gate-1] if gate<=len(self.passes) else self.tmax
        start,stop=max(0.,end0-pre),min(self.tmax,end0+post)
        if stop<=start:raise SystemExit("说明指定的片段没有有效时长，请调整 pre 或 post。")
        return start,stop

class Viewer:
    """复用同一场景的 OpenGL 上下文，只在切换场次时重建。"""
    def __init__(self):
        self.owner=None
        self.r=None
    def close(self):
        if self.r is not None:
            self.r.close()
            self.r=None
            self.owner=None

    def render(self,fl,t,overview=None,side=None):
        m,data=fl.phy()
        if self.owner is not fl:
            self.close()
            self.r=mj.Renderer(m,height=VH,width=VW,max_geom=2500)
            self.owner=fl
        state,i=fl.sample(t)
        data.qpos[:7]=state
        mj.mj_forward(m,data)
        cam=mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.type=mj.mjtCamera.mjCAMERA_FREE
        a=fl.azimuth[i]
        pt=state[:3].copy()
        if overview is not None:
            bounds=np.vstack((fl.gates[:,:3],fl.pos))
            cam.lookat[:]=(bounds.max(0)+bounds.min(0))/2
            cam.distance=np.ptp(bounds[:,0])*1.2
            cam.elevation=-36
            cam.azimuth=float(overview)
        elif side is not None:
            target=fl.gates[side-1,:3]
            cam.lookat[:]=pt*.45+target*.55
            cam.distance=6.4
            cam.elevation=-16
            cam.azimuth=float(fl.gates[side-1,3]+58)
        else:
            v=np.array([math.cos(np.radians(a)),math.sin(np.radians(a)),0])
            cam.lookat[:]=pt+v*.60
            cam.lookat[2]+=.08
            cam.distance=4.4
            cam.elevation=-20
            cam.azimuth=a
        self.r.update_scene(data,camera=cam)
        sc=self.r.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        sc.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        sc.flags[mj.mjtRndFlag.mjRND_FOG]=0
        def line(points,color,size,skip=False):
            rgba=np.array(color,dtype='f')
            typ=mj.mjtGeom.mjGEOM_CAPSULE
            for k,(p,q) in enumerate(zip(points,points[1:])):
                if skip and k%2:continue
                if sc.ngeom>=sc.maxgeom:break
                if not (np.isfinite(p).all() and np.isfinite(q).all()) or (p==q).all():continue
                geom=sc.geoms[sc.ngeom]
                mj.mjv_initGeom(geom,typ,ZERO,ZERO,IDENTITY,rgba)
                mj.mjv_connector(geom,typ,size,p,q)
                sc.ngeom+=1
        if overview is not None:
            line(fl.pos[:i+1:6],[.10,.38,.96,1],.061)
        else:
            line(np.vstack([fl.pos[max(0,i-100):max(i-1,0):4],pt]),[.10,.38,.96,1],.018)
            # 沿实测时间轴标出最近一段参考，橙点为当拍参考位置。
            line(fl.ref[max(0,i-100):i+1:5],[.95,.39,.11,1],.013,True)
            if np.isfinite(fl.ref[i]).all() and sc.ngeom<sc.maxgeom:
                geom=sc.geoms[sc.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,.045),fl.ref[i],IDENTITY,
                                np.array([.90,.24,.06,1.],dtype="f"))
                sc.ngeom+=1
        return Image.fromarray(self.r.render())

def number(z):
    if not np.isfinite(z):return "—"
    return f"{0. if abs(z)<.005 else z:+.2f}"

def limit(*values,minimum=.1):
    """向上取整到便于读数的坐标上限。忽略未记录的值。"""
    mx=minimum
    for data in values:
        valid=data[np.isfinite(data)]
        if valid.size:mx=max(mx,float(np.max(valid)))
    step=10**math.floor(math.log10(mx))/5
    return math.ceil(mx/step)*step

def paths(times,values,x,y):
    """缺失值不连线。"""
    ok=np.isfinite(values)
    starts=np.flatnonzero(ok & ~np.r_[False,ok[:-1]])
    stops=np.flatnonzero(ok & ~np.r_[ok[1:],False])+1
    return [list(zip(x(times[i:j]),y(values[i:j]))) for i,j in zip(starts,stops)]

def trace(d,parts,color,width=3):
    for xy in parts:
        if len(xy)>1:d.line(xy,fill=color,width=width,joint="curve")
        if xy:
            x,y=xy[-1]
            d.ellipse((x-3,y-3,x+3,y+3),fill=color)

def wind_dial(d,fl,i):
    # 水平箭头表示空气流动方向。全程使用固定比例尺，竖直分量单列。
    wx,wy,wz=fl.wind[i]
    cx,cy,r=974,151,44
    panel(d,(908,76,1258,222),CARD)
    d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=DEEP,outline="#476482",width=2)
    d.ellipse((cx-r/2,cy-r/2,cx+r/2,cy+r/2),outline="#314f6d")
    d.line((cx-r,cy,cx+r,cy),fill="#45688b")
    d.line((cx,cy-r,cx,cy+r),fill="#45688b")
    tx(d,(cx,cy-r-12),"+Y",15,MUTED,True,True,"mm")
    tx(d,(cx+r+14,cy),"+X",15,MUTED,True,True,"mm")
    tx(d,(cx,cy+r+13),"水平风",14,MUTED,False,False,"mm")
    if np.isfinite([wx,wy]).all():
        v=np.array([wx,-wy])*r/fl.wind_max
        n=np.linalg.norm(v)
        tip=np.array([cx,cy])+v
        if n>=5:
            u=v/n
            end=tip-u*min(n,10)
            wing=np.array([-u[1],u[0]])*min(n*.55,5)
            d.line((cx,cy,*end),fill=ORNG,width=4)
            d.polygon([tuple(tip),tuple(end+wing),tuple(end-wing)],fill=ORNG)
        else:
            d.ellipse((*list(tip-2),*list(tip+2)),fill=ORNG)
        d.ellipse((cx-2,cy-2,cx+2,cy+2),fill=TEXT)
    tx(d,(1054,100),"风速",17,TEXT,True)
    tx(d,(1241,100),unit_text(np.linalg.norm(fl.wind[i]),"m/s"),21,ORNG,True,True,"rm",132)
    for k,(axis,z) in enumerate(zip("XYZ",(wx,wy,wz))):
        y=136+30*k
        tx(d,(1055,y),axis,18,MUTED,False,True)
        tx(d,(1241,y),number(z),19,TEXT,False,True,"rm",130)

def signals(d,fl,i,note):
    wind_dial(d,fl,i)
    panel(d,(908,233,1258,580),CARD)
    tx(d,(925,256),"气动加速度幅值",17,TEXT,True)
    tx(d,(1240,256),"m/s²",17,MUTED,False,True,"rm")
    for x,title,color in [(925,"真值",ORNG),(1011,f"{fl.horizon} 拍前预测",ACC)]:
        d.line((x,285,x+20,285),fill=color,width=3)
        tx(d,(x+28,285),title,15,color)
    tx(d,(1240,285),"最近 3 秒",15,MUTED,False,False,"rm")
    xp=lambda t:1240+(t-fl.time[i])*87
    yp=lambda z:392-86*z/fl.dist_max
    for tick in (0,fl.dist_max*.5,fl.dist_max):
        y=yp(tick)
        tx(d,(968,y),f"{tick:.2f}",14,MUTED,False,True,"rm",45)
        d.line((979,y,1240,y),fill="#37536e")
    window=slice(max(0,i-150),i+1)
    for values,color in [(fl.true_norm,ORNG),(fl.hat_norm,ACC)]:
        trace(d,paths(fl.time[window],values[window],xp,yp),color,2)
    if note:
        tx(d,(925,430),note[0],20,ACC,True,maxw=315)
        block(d,(925,461),note[1],313,17,TEXT,False,25,maxheight=112)
    else:
        d.line((925,414,1240,414),fill="#415d79")
        tx(d,(925,436),"m/s²",16,MUTED,False,True)
        for k,axis in enumerate("XYZ"):
            tx(d,(1077+81*k,436),axis,16,MUTED,True,True,"rm")
        for j,(text,v,c) in enumerate([("扰动真值",fl.d_true[i],ORNG),("对应预测",fl.aligned[i],ACC),
                                        ("当拍补偿",fl.comp[i],TEXT)]):
            y=472+j*38
            tx(d,(925,y),text,16,c)
            for k,z in enumerate(v):
                tx(d,(1077+81*k,y),number(z),19,c,False,True,"rm",68)



def time_text(x):
    return "—" if x is None else f"{float(x):.3f} s"

def header(d,project,author,label):
    x=22
    panel(d,(x,17,x+57,55),ACC,5)
    tx(d,(x+28,36),project,24,INK,True,True,"mm")
    tx(d,(94,36),"计算机控制技术",22,TEXT,True)
    d.line((269,24,269,49),fill="#52637a",width=2)
    tx(d,(291,36),label,24,TEXT,True,maxw=525)
    tx(d,(1255,36),author,19,MUTED,False,False,"rm",420)

def strip(d,fl,i,done=False):
    n=fl.n
    a=fl.target[i]
    passed=fl.row["passed"] if done else a
    x=22
    y=604
    step=(1236+5)/n
    for j in range(n):
        c=ACC if j<passed else (ORNG if not done else FAIL) if j==a else CARD2
        left=round(x+step*j); right=round(x+step*(j+1))-5
        panel(d,(left,y,right,y+28),c,4)
        tx(d,((left+right)//2,y+14),f"G{j+1:02d}",17,INK if c!=CARD2 else MUTED,False,True,"mm")

def unit_text(value,unit):
    return f"{float(value):.2f} {unit}" if np.isfinite(value) else "—"

def layer_text(width):
    """按顺序列出各隐藏层宽度，过长时缩写。完整结构见该组训练记录。"""
    if not width:return "—"
    layers=str(width).split("x")
    label="×".join(layers)
    if len(label)>12:
        return (layers[0]+"×…×"+layers[-1]) if len(layers[0])+len(layers[-1])<=9 else label[:9]+"…"
    return label

def role_text(record):
    txt={"teacher":"教师网络","student":"自训网络"}.get(record.get("model_role"),"")
    width=record.get("width")
    return f"{txt}  ·  隐藏层 {layer_text(width)}" if width else txt


def dashboard(plot,fl,t,desc,author="",notes=None,done=False):
    """将统计量与比赛画面放在同一时刻，触线时间始终取自裁判。"""
    i=fl.index(t)
    j=fl.target[i]
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,"P2",author,desc)
    im.paste(plot,(22,76))
    role=role_text(fl.row)
    width=65 if len(fl.name)<=4 else 120
    panel(d,(35,89,35+width+(264 if role else 28),124),INK,5)
    tx(d,(48,106),fl.name,21,TEXT,False,True,"lm",width)
    tx(d,(52+width,106),role,17,ACC,maxw=240)
    reference=np.isfinite(fl.ref[i]).all()
    panel(d,(35,533,364 if reference else 171,567),INK,5)
    d.line((50,550,84,550),fill="#508eff",width=4)
    tx(d,(92,550),"已飞轨迹",16)
    if reference:
        for x in [181,196,211]:d.line((x,550,x+7,550),fill="#fc865d",width=4)
        d.ellipse((222,545,232,555),fill="#fc865d")
        tx(d,(246,550),"参考轨迹与位置",16)
    if fl.rid:
        panel(d,(606,533,877,567),INK,5)
        tx(d,(864,550),"批次  "+fl.rid,17,TEXT,False,False,"rm",243)
    signals(d,fl,i,notes)
    strip(d,fl,i,done)
    fields=[(22,"已通过",f"{fl.row['passed'] if done else j} / {fl.n}"),
            (217,"仿真用时",f"{min(t,fl.tmax):.3f} s"),
            (432,"飞行速度",f"{fl.speeds[i]:.2f} m/s"),
            (662,"飞行高度",f"{fl.height[i]:.2f} m"),
            (867,"位置跟踪误差",unit_text(fl.err[i],"m"))]
    for x,label,value in fields:
        tx(d,(x,655),label,16,MUTED)
        tx(d,(x,688),value,28,TEXT,False,True)
    tx(d,(1255,655),"裁判记录",16,MUTED,False,False,"rm")
    tx(d,(1255,688),status(fl.row["status"]) if done else f"目标 G{j+1:02d}",22,
       (ACC if fl.row["status"]=="finish" else FAIL) if done else ORNG,True,False,"rm",150)
    if done:
        good=fl.row["status"]=="finish"
        val=status(fl.row["status"])+"   "+time_text(fl.tmax)
        panel(d,(604,89,877,132),ACC if good else ORNG,5)
        tx(d,(740,110),val,22,INK,True,False,"mm",240)
    return im

def cover(plot,fl,s,author,method):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    im.paste(plot,(22,164))
    header(d,s["project"],author,"Quadrotor Neural Control   /   Autonomous Racing")
    title="随机风场下四旋翼无人机的神经网络抗扰控制"
    tx(d,(22,109),title,37,TEXT,True,maxw=1226)
    panel(d,(908,164,1258,668),CARD)
    if method:
        tx(d,(929,202),"设计思路",21,ACC,True)
        block(d,(929,246),method,303,20,TEXT,False,33)
    else:
        tx(d,(929,202),"回放场次   "+fl.name,21,ACC,True)
        tx(d,(929,254),role_text(fl.row) or "气动扰动预测",23,TEXT,True,maxw=300)
        calls=fl.row.get("active_steps")
        if calls is not None:
            tx(d,(929,309),f"预测 {fl.horizon} 拍   /   网络修正 {calls} 拍",19,MUTED)
    d.line((930,367,1236,367),fill="#37516b")
    tx(d,(929,403),"仿真赛道",17,MUTED)
    tx(d,(929,446),f"{fl.n} 道矩形门  /  已知门位",23,TEXT,True)
    tx(d,(929,504),"统一测试",17,MUTED)
    tx(d,(929,548),"3 场标准赛   +   10 场变化赛",22,TEXT,True)
    tx(d,(929,620),"MuJoCo   /   250 Hz",23,ORNG,False,True)
    tx(d,(22,695),"蓝线为实际航迹。风速与气动扰动真值仅随录像展示。",16,MUTED)
    tx(d,(1257,695),"批次编号   "+s["run_id"],17,MUTED,False,False,"rm")
    return im

def summary_panel(s,author):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,s["project"],author,"正式比赛记录")
    rows=s["runs"]
    n=16
    cols=[42,144,264,385,547]
    panel(d,(22,78,745,657),CARD)
    for x,col in zip(cols,["场次","状态","通过","仿真用时","场次编号"]):tx(d,(x,102),col,17,MUTED,True)
    for index,row in enumerate(rows):
        y=145+39*index
        good=row["status"]=="finish"
        best=good and row["name"].startswith("T") and row["time_s"]==s.get("best_s")
        if index%2==0 or best:panel(d,(28,y-18,739,y+18),BEST if best else CARD2,3)
        tx(d,(cols[0],y),row["name"],20,TEXT,False,True)
        tx(d,(cols[1],y),status(row["status"]),18,ACC if good else FAIL,True,False,"lm",109)
        tx(d,(cols[2],y),f'{row["passed"]} / {n}',18,TEXT,False,True)
        tx(d,(cols[3],y),f'{row["time_s"]:.6f} s',18,TEXT if good else MUTED,False,True)
        tx(d,(cols[4],y),row.get("id",""),17,MUTED,False,True,"lm",176)
    panel(d,(763,78,1258,657),CARD)
    for y,lab,txt in [
        (120,"标准赛  /  完赛场数",f'{s["standard_successes"]} / 3'),
        (300,"变化赛  /  完赛场数",f'{s["successes"]} / 10'),
        (480,"标准赛  /  最快有效时间",time_text(s.get("best_s")))]:
        tx(d,(789,y),lab,20,MUTED,True)
        tx(d,(789,y+71),txt,46,ACC if y==480 else TEXT,False,True)
        if y < 480:d.line((790,y+141,1232,y+141),fill="#45607c")
    info="蓝色高亮标出标准赛最快完赛场次。" if s.get("best_s") is not None else "标准赛无完赛记录。"
    tx(d,(22,689),info+"未完赛时显示终止时刻。",17,MUTED)
    tx(d,(1257,689),"批次编号   "+str(s["run_id"]),21,ORNG,True,False,"rm",850)
    return im


def load_result(root):
    if not (root/"summary.json").is_file():
        raise SystemExit(f"找不到 {root}/summary.json。请先运行相应的比赛或短试验。")
    s=json.loads((root/"summary.json").read_text(encoding="utf-8-sig"))
    if s.get("project")!="P2" or s.get("version")!="predict-13" or not s.get("runs"):
        raise SystemExit("请使用第 15 版预测补偿工程生成的有效记录。")
    if s.get("batch")=="official":
        from run import statistics,batch_id
        fields=statistics(s["project"],s["runs"])
        rid=batch_id(s["project"],s["files"],s["runs"])
        if (len(s["runs"])!=13 or any(k not in s or s[k]!=v for k,v in fields.items())
                or s["run_id"]!=rid or any(r["id"]!=rid+"-"+r["name"] for r in s["runs"])):
            raise SystemExit("正式记录不一致，请重新运行整批。")
    from hashlib import sha256
    for row in s["runs"]:
        path=root/"trajectories"/(row["name"]+".npz")
        if not path.is_file():raise SystemExit(f"缺少 {path}，请恢复完整记录。")
        check=row.get("trajectory_sha256")
        if check and sha256(path.read_bytes()).hexdigest()!=check:
            raise SystemExit(f"{path} 与汇总记录不一致，请恢复同一批次文件。")
    return s

def script(s,notes,only):
    rows=s["runs"]
    if only:
        pick=next((r for r in rows if r["name"]==only),None)
        if not pick:raise SystemExit("未找到场次 "+only)
        mode="正式赛" if s.get("batch")=="official" else "练习"
        return [("full",pick,math.ceil(pick["time_s"]*FPS)+FPS,mode+"回放   /   正常速度",None)]
    if len(rows)!=13:
        return [("full",r,math.ceil(r["time_s"]*FPS)+FPS,"练习回放   /   正常速度",None) for r in rows]
    candidates=[r for r in rows if str(r["name"]).startswith("T") and r["status"]=="finish"]
    ref=min(candidates,key=lambda x:x["time_s"]) if candidates else max(rows,key=lambda x:x["passed"])
    plan=[("intro",ref,14*FPS,"",None)]
    for idx,item in enumerate(notes.get("questions",[])):
        plan.append(("question",ref,16*FPS,f"仿真实验   /   {idx+1:02d}",item))
    for k,r in enumerate(rows):
        label="标准赛" if k<3 else "变化赛"
        speed=float(r["time_s"])/5
        plan.append(("race",r,6*FPS,f"{label}   {k+1:02d} / 13     ×{speed:.2f}",None))
    caption="标准赛最快完赛场次" if candidates else "通过门数最多的场次"
    plan.append(("full",ref,math.ceil(ref["time_s"]*FPS)+FPS,caption+"   /   正常速度",None))
    for k,item in enumerate(notes.get("review",[])):
        run=item.get("run",ref["name"])
        who=next((r for r in rows if r["name"]==run),None)
        if who is None:raise SystemExit("找不到说明指定的场次 "+str(run))
        plan.append(("review",who,11*FPS,"关键赛段   /   "+item.get("title","实验复盘"),item))
    plan.append(("summary",ref,17*FPS,"",None))
    return plan

def trial_records(root,rows):
    """只在各组可比的同一时段内计算示例统计量。"""
    series={}
    for row in rows:
        name=row["name"]
        with logdata(root,name) as f:
            t=f["time"]
            if len(t)==0:raise SystemExit(f"{name} 无有效记录，请重跑短试验。")
            blank=np.full((len(t),3),np.nan)
            norm=lambda u:np.linalg.norm(u,axis=1)
            truth=f.get("d_true",blank)
            hat=aligned_prediction(f.get("d_hat",blank),int(row["horizon"]))
            control=f.get("control",blank)
            du=np.r_[np.nan,norm(np.diff(control,axis=0))]
            series[row["group"]]=dict(time=t,err=norm(f["qpos"][:,:3]-f.get("ref",blank)),
                du=du,d=norm(truth-hat),true=norm(truth),predict=norm(hat),row=row)
    end=min(float(r["time_s"]) for r in rows)
    if not np.isfinite(end) or end<=0:raise SystemExit("短试验没有共同的有效时间段。")
    for record in series.values():
        mask=record["time"]<end-1e-8
        for key in record.keys()-{"row"}:record[key]=record[key][mask]
    return series,end


def trial_sheets(series,end,caption,author,students,scale,seed):
    card=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(card)
    header(d,"P2",author,"短航段对照   /   "+caption)
    tx(d,(22,88),f"相同参考轨迹与来风   /   随机种子 {seed}",19,ORNG,True,maxw=720)
    tx(d,(1255,88),"共同区间   /   0 至 "+time_text(end),18,MUTED,False,False,"rm")
    colors={"A":"#d4dfeb","B":ORNG,"C":ACC}
    colors.update(zip(students,[ACC,ORNG,"#e1b4ff"]))
    titles={"A":"无补偿","B":"滤波","C":"教师网络"}
    for key in students:
        titles[key]=layer_text(series[key]["row"]["width"])
    lines=[]
    for col in range(2):
        x=22+628*col
        panel(d,(x,117,x+608,643),CARD,10)
        if col==0:
            title="补偿效果"
            curves=[[(g,key) for g in "ABC"] for key in ("err","du")]
            labels=("位置误差  /  m","相邻两拍指令之差  /  m/s²")
        elif not students:
            title="C  教师网络"
            curves=[[("C","true"),("C","predict")],[("C","d")]]
            labels=("气动加速度  /  m/s²","预测误差  /  m/s²")
        else:
            title="自训网络"
            curves=[[(g,key) for g in students] for key in ("err","d")]
            labels=("位置误差  /  m","预测误差  /  m/s²")
        tx(d,(x+19,151),title,21,TEXT,True)
        color=lambda g,key:ORNG if key=="true" else colors[g]
        for j,(g,key) in enumerate(curves[0]):
            step=450//len(curves[0])
            px=x+148+j*step
            s={"true":"真值","predict":"对应预测"}.get(key,g+"  "+titles[g])
            d.line((px,151,px+16,151),fill=color(g,key),width=3)
            tx(d,(px+23,151),s,17,color(g,key),True,maxw=step-27)
        for j,field in enumerate(curves):
            y=219+227*j
            tx(d,(x+19,y-29),labels[j],17,MUTED)
            high=scale[field[0][1]] if col and students else limit(*(series[g][key] for g,key in field))
            xp=lambda t:x+80+499*t/end
            yp=lambda z:y+141-141*z/high
            for val in np.linspace(0,high,3):
                level=yp(val)
                d.line((xp(0),level,xp(end),level),fill="#39536d")
                tx(d,(x+70,level),f"{val:.2f}",15,MUTED,False,True,"rm",56)
            for sec in np.linspace(0,end,5):
                tx(d,(xp(sec),y+161),f"{sec:.2f}"+(" s" if sec==end else ""),15,MUTED,False,True,"mm")
            any_valid=False
            for g,key in field:
                vals=series[g][key]
                parts=paths(series[g]["time"],vals,xp,yp)
                if parts:any_valid=True
                for path in parts:
                    times=(np.asarray(path)[:,0]-xp(0))*end/(xp(end)-xp(0))
                    lines.append((times,path,color(g,key)))
            if not any_valid:tx(d,(x+325,y+62),"缺少记录",16,MUTED,False,False,"mm")
    info="三轴向量取模长，各图纵轴独立。预测按目标时刻对齐，重合曲线可能相互遮挡。"
    if all(z["row"].get("comp_rms")==0 for z in series.values()):
        info="本风况各组补偿增量均为零，请核对控制器及 self.comp 记录。重合曲线可能相互遮挡。"
    tx(d,(22,681),info,16,MUTED)
    count=math.ceil(end*FPS)
    for k in range(count+1):
        time=min(k/FPS,end)
        img=card.copy()
        d=ImageDraw.Draw(img)
        for times,path,c in lines:
            # 两列共用相同的时间轴。每个点按记录的采样时刻出现。
            stop=np.searchsorted(times,time+1e-8,side="right")
            if stop:trace(d,[path[:stop]],c)
        tx(d,(1255,678),time_text(time),24,ACC,True,True,"rm")
        yield img.tobytes()
    for _ in range(2*FPS):yield img.tobytes()


def trial_summary(trials,author,students,page,seed,rid=""):
    im=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(im)
    header(d,"P2",author,"短航段对照   /   共同区间统计"+page)
    groups=["A","B","C",*students]
    def rms(values):
        valid=values[np.isfinite(values)]
        return f"{np.sqrt(np.mean(valid**2)):.4f}" if valid.size else "—"
    # 三种风况并排，所有值取共同有效时段，无效或未启用的量留空。
    for col,(caption,series,end) in enumerate(trials):
        x=22+416*col
        panel(d,(x,88,x+404,568),CARD)
        tx(d,(x+16,121),caption,23,ACC,True)
        tx(d,(x+388,121),"统计至 "+time_text(end),16,MUTED,False,False,"rm")
        columns=[x+31,x+104,x+188,x+267,x+353]
        for xi,txt in zip(columns,["组","隐藏层","跟踪","预测","指令变化"]):
            tx(d,(xi,174),txt,17,TEXT,True,False,"mm")
        for xi,txt in zip(columns[2:],["m","m/s²","m/s²"]):
            tx(d,(xi,200),txt,15,MUTED,False,True,"mm")
        for n,g in enumerate(groups):
            z=series[g]
            row=z["row"]
            width=layer_text(row["width"])
            y=244+n*285//(len(groups)-1) if students else 272+n*100
            if n%2==0:panel(d,(x+8,y-24,x+396,y+24),CARD2,4)
            vals=[g,width,rms(z["err"]),rms(z["d"]),rms(z["du"])]
            for k,(xi,txt) in enumerate(zip(columns,vals)):
                c=ORNG if k==0 and row["status"]!="elapsed" else ACC if k==0 else TEXT
                tx(d,(xi,y),txt,19,c,k==0,txt!="—","mm",[42,86,76,76,80][k])
    footer="A  无补偿      B  传统滤波      C  教师网络"
    if students:footer+="      D 系列  自训网络（按层列出宽度）"
    tx(d,(22,606),footer,18,TEXT,True)
    if rid:tx(d,(1257,606),f"种子 {seed}    /    {rid}",17,MUTED,False,False,"rm",450)
    tx(d,(22,646),"跟踪与预测列为三维误差的均方根。指令变化为相邻两拍指令之差的均方根。橙色组号标出提前终止的试验。",17,MUTED)
    horizons="滤波持值 1 拍，教师网络 "+str(trials[0][1]["C"]["row"]["horizon"])+" 拍"
    if students:horizons+="，自训网络 "+str(trials[0][1][students[0]]["row"]["horizon"])+" 拍"
    tx(d,(22,682),horizons+"。从第 16 拍起按目标时刻对齐真值。横线表示无有效值。",17,MUTED)
    return im


def comparison(root,s,author):
    seed=s.get("seed","—")
    models=s.get("models",[])
    codes=[f"D{i+1}" for i in range(len(models))]
    groups={"A","B","C",*codes}
    if (s.get("control_only")!=(len(codes)==0)
            or len(s["runs"])!=3*len(groups)):
        raise SystemExit("短试验分组不完整，请核对自训网络清单。")
    # 每屏最多显示三条学生曲线。分页前先按该风况的全部组计算共同区间和坐标范围。
    pages=[codes[i:i+3] for i in range(0,len(codes),3)] or [[]]
    def label(i):
        return f"   /   {i+1} / {len(pages)}" if len(pages)>1 else ""
    trials=[]
    for name,caption in [("calm","静风"),("trial","变风"),("fast","快变风")]:
        rows=[r for r in s["runs"] if r["condition"]==name]
        if len(rows)!=len(groups) or {r["group"] for r in rows}!=groups:
            raise SystemExit("同一批次应有三种风况，每种均含相同分组。")
        series,end=trial_records(root,rows)
        for code,model in zip(codes,models):
            if series[code]["row"]["width"]!=model["width"]:
                raise SystemExit(f"{caption}的 {code} 组与自训网络清单不一致。")
        trials.append((caption,series,end))
        print(f"{caption}   {len(rows)} 组   共同区间 0 至 {end:.3f} s",flush=True)
        scale={key:limit(*(series[g][key] for g in codes)) for key in ("err","d")}
        for i,students in enumerate(pages):
            yield from trial_sheets(series,end,caption+label(i),author,students,scale,seed)
    for i,students in enumerate(pages):
        frame=trial_summary(trials,author,students,label(i),seed,s.get("run_id","")).tobytes()
        for _ in range(7*FPS):yield frame



def generate(root,s,author,notes,only=None,rate=1):
    if s.get("batch")=="experiments":
        yield from comparison(root,s,author)
        return
    v=Viewer()
    fl=None
    try:
        for kind,row,count,title,item in script(s,notes,only):
            print(f'{kind:10s}  {row["name"]:6s} {count/FPS:7.2f} s',flush=True)
            if kind=="summary":
                frame=summary_panel(s,author).tobytes()
                for _ in range(count):yield frame
                continue
            if fl is None or row["name"]!=fl.name:
                fl=Flight(root,row,s.get("run_id",""))
            if kind in ("review","question"):
                gate=int(item.get("gate",1))
                t0,t1=fl.section(gate,float(item.get("pre",4)),float(item.get("post",1)))
                note=(item.get("label",""),item.get("body",""))
                title+="     ×"+f"{(t1-t0)*FPS/count:.2f}"
            else:
                t0,t1=0.,fl.tmax
                note=None
            motion=5*FPS if kind=="race" else count-FPS if kind=="full" else count
            increment=rate if kind in ("review","intro","question") else 1
            for pos in range(0,motion,increment):
                u=pos/max(1,motion-1)
                t=t0+u*(t1-t0)
                if kind=="full":t=min(pos/FPS,t1)
                if kind=="intro":
                    angle=83+16*u
                    render=v.render(fl,t,angle)
                    frame=cover(render,fl,s,author,notes.get("method"))
                else:
                    side=gate if (kind=="review" or kind=="question") and item.get("side") and gate<=fl.n else None
                    render=v.render(fl,t,side=side)
                    frame=dashboard(render,fl,t,title,author,note)
                b=frame.tobytes()
                for _ in range(min(increment,motion-pos)):yield b
            if motion<count:
                frame=dashboard(v.render(fl,fl.tmax),fl,fl.tmax,title,author,None,True).tobytes()
                for _ in range(count-motion):yield frame
    finally:
        v.close()

def encode(args):
    root=args.results
    s=load_result(root)
    notes=json.loads(args.notes.read_text("utf-8-sig")) if args.notes else {}
    if s.get("batch")=="experiments" and (args.run or args.notes):
        raise SystemExit("短航段按组展示。请去掉 --run 和 --notes。")
    rid=s.get("run_id",s.get("batch",""))
    if args.output.suffix.lower()!=".mp4":
        raise SystemExit("--output 请使用 .mp4 文件名。")
    args.output.parent.mkdir(exist_ok=True,parents=True)
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-hide_banner","-loglevel","error","-y",
         "-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0"]
    if args.audio:cmd+=["-i",str(args.audio),"-c:a","aac","-b:a","112k","-af","apad","-shortest"]
    cmd+=["-vcodec","libx264","-preset","veryfast","-threads","3","-crf","19","-pix_fmt","yuv420p",
          "-movflags","+faststart","-metadata",f'title={s["project"]}  {rid}',str(args.output)]
    n=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
        try:
            for frame in generate(root,s,args.author,notes,args.run,args.step):
                proc.stdin.write(frame)
                n+=1
        finally:
            proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("视频编码失败。")
    print(f"已录制 {n} 帧，时长 {n/FPS:.2f} 秒，批次 {rid}，文件 {args.output}")

def main():
    ap=argparse.ArgumentParser(description="根据裁判实测文件渲染赛后录像，不运行控制程序。")
    ap.add_argument("--results",type=Path,default=Path("results"),help="记录目录，例如 practice、experiments、experiments_test/种子")
    ap.add_argument("--output",type=Path,default=Path("replay.mp4"))
    ap.add_argument("--author",default="",help="可选的作者标注（显示在回放标题栏）")
    ap.add_argument("--notes",type=Path,help="自定义说明 JSON 文件")
    ap.add_argument("--audio",type=Path,help="可选的完整配音 WAV 文件，开头从视频零秒算起")
    ap.add_argument("--run",help="只回放一场，例如 T1 或 demo")
    ap.add_argument("--step",type=int,default=1,choices=[1,2],help="仅讲解部分可减少重绘次数")
    encode(ap.parse_args())

if __name__=="__main__":
    main()

