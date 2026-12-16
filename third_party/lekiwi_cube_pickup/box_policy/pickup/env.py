"""Parked-base SO-101 pickup curriculum, real action units, image-derived target pose."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import json
import gymnasium as gym
import mujoco
import numpy as np
import cv2,yaml
from box_policy.pickup.build import make_model,hardware_limits,NAMES,ROOT
from box_policy.env import _look_at


class PickupEnv(gym.Env):
    def __init__(self,cube_size=.03,render_observations=True):
        self.size=cube_size;self.model=make_model(cube_size);self.data=mujoco.MjData(self.model)
        self.limits=hardware_limits()
        for i,n in enumerate(NAMES[:5]):
            self.limits[i]=np.degrees(self.model.joint('so101/'+n).range)
        self.qadr=np.array([self.model.joint('so101/'+n).qposadr[0] for n in NAMES])
        self.dadr=np.array([self.model.joint('so101/'+n).dofadr[0] for n in NAMES])
        self.act=np.array([self.model.actuator('so101/'+n).id for n in NAMES])
        self.site=self.model.site('so101/grasp_center').id
        self.action_space=gym.spaces.Box(np.r_[self.limits[:,0],[-.12,-.12,-25]].astype(np.float32),np.r_[self.limits[:,1],[.12,.12,25]].astype(np.float32))
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(19,),np.float32)
        self.render_observations=render_observations;self.renderer=None;self.last_rgb=None
        intr=yaml.safe_load((ROOT/'assignment4/config/camera_intrinsics.yaml').read_text())
        self.K=np.array(intr['camera_matrix']['data']).reshape(3,3);self.D=np.array(intr['distortion_coefficients']['data'])
        yy,xx=np.indices((480,640),dtype=np.float32);points=np.stack([xx,yy],axis=-1).reshape(-1,1,2)
        norm=cv2.undistortPoints(points,self.K,self.D).reshape(480,640,2);fy=self.K[1,1]
        self.mapx=(norm[:,:,0]*fy+320).astype(np.float32);self.mapy=(norm[:,:,1]*fy+240).astype(np.float32)
        self.detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        self.target_estimate=np.zeros(3);self.visible=False;self.steps=0;self.hold=0

    @staticmethod
    def to_model(q):return np.r_[np.radians(q[:5]),np.radians(-10+1.1*q[5])]
    @staticmethod
    def from_model(q):return np.r_[np.degrees(q[:5]),(np.degrees(q[5])+10)/1.1]
    def joints(self):return self.from_model(self.data.qpos[self.qadr])
    def ee(self):return self.data.site_xpos[self.site].copy()

    def ik(self,position,start=None,direction=np.array([0,0,-1.])):
        q=np.array(start if start is not None else [0,40,-20,70,0,100],float)[:6].copy()
        original=self.data.qpos.copy()
        def task(q):
            self.data.qpos[self.qadr]=self.to_model(q);mujoco.mj_forward(self.model,self.data)
            rot=self.data.site_xmat[self.site].reshape(3,3)
            return np.r_[self.ee(),.04*rot[:,0]]
        goal=np.r_[position,.04*direction]
        for _ in range(150):
            current=task(q);error=goal-current
            if np.linalg.norm(error)<1e-5:break
            J=np.zeros((6,4))
            for j in range(4):
                other=q.copy();other[j]+=.01;J[:,j]=(task(other)-current)/np.radians(.01)
            delta=J.T@np.linalg.solve(J@J.T+.01**2*np.eye(6),error)
            q[:4]+=np.clip(np.degrees(delta),-5,5)
            q[:5]=np.clip(q[:5],self.limits[:5,0],self.limits[:5,1])
        error=float(np.linalg.norm(task(q)[:3]-position))
        self.data.qpos[:]=original;mujoco.mj_forward(self.model,self.data)
        return q,error

    def reset(self,seed=None,options=None):
        super().reset(seed=seed);mujoco.mj_resetData(self.model,self.data);self.steps=0;self.hold=0
        self.approach_yaw=float((options or {}).get('approach_yaw_deg',self.np_random.uniform(-180,180)))*np.pi/180
        yaw=self.approach_yaw
        self.planar_R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        body=self.model.body('base_plate_layer1-v5-1').id
        self.model.body_quat[body]=[np.cos((yaw-np.pi/2)/2),0,0,np.sin((yaw-np.pi/2)/2)]
        # Local approach direction varies within the calibrated pan travel.
        settings=options or {}
        x=float(self.np_random.uniform(*settings.get('spawn_x_range',(.26,.31))));y=float(self.np_random.uniform(*settings.get('spawn_y_range',(-.025,.025))))
        for marker_id,offset in ((1,0),(2,.14),(3,-.14)):
            adr=self.model.joint(f'pickup_box_{marker_id}_free').qposadr[0]
            box_yaw=self.np_random.uniform(-np.pi,np.pi)
            xy=self.planar_R@np.array([x,y+offset])
            self.data.qpos[adr:adr+7]=[*xy,self.size/2, np.cos(box_yaw/2),0,0,np.sin(box_yaw/2)]
        mujoco.mj_forward(self.model,self.data)
        target=self.data.body('pickup_box_1').xpos.copy()
        hover=np.array([0.,0.,float(settings.get('hover_height',.09))])
        jitter=float(settings.get('hover_xy_jitter',0.))
        hover[:2]=self.planar_R@self.np_random.uniform(-jitter,jitter,2)
        start,error=self.ik(target+hover)
        if error>.008:raise RuntimeError(f'Hover not reachable: {error}')
        self.data.qpos[self.qadr]=self.to_model(start);self.data.ctrl[self.act]=self.to_model(start)
        mujoco.mj_forward(self.model,self.data)
        self.initial_z=float(target[2]);self.previous_distance=float(np.linalg.norm(self.ee()-target))
        self.target_estimate[:]=0;self.visible=False
        self._detect()
        self.baseline_positions={k:self.data.body(f'pickup_box_{k}').xpos.copy() for k in (2,3)}
        return self._obs(),self._info()

    def _detect(self):
        if not self.render_observations:
            self.visible=False
            return
        rgb=self.render();corners,ids,_=self.detector.detectMarkers(rgb);self.visible=False
        # Small real-image markers can fail native-resolution thresholding.
        # Retry only when the target is missing, then map corners back to the
        # original calibrated pixel coordinates before PnP (K/D stay unchanged).
        if ids is None or 1 not in ids.ravel():
            enlarged=cv2.resize(rgb,None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR)
            recovered,recovered_ids,_=self.detector.detectMarkers(enlarged)
            if recovered_ids is not None and 1 in recovered_ids.ravel():
                corners=[c/2 for c in recovered];ids=recovered_ids
        if ids is None:return
        h=(self.size*.9*.75)/2;obj=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],float)
        cam=self.model.camera('pickup_front').id;R=self.data.cam_xmat[cam].reshape(3,3)
        # MuJoCo camera +x right,+y up,-z forward -> OpenCV +x right,+y down,+z forward.
        optical=R@np.diag([1,-1,-1])
        best=None
        for c,k in zip(corners,ids.ravel()):
            if k!=1:continue
            ok,rv,tv=cv2.solvePnP(obj,c.reshape(4,2).astype(float),self.K,self.D,flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok or tv[2,0]<=0:continue
            centre=optical@tv.ravel()+self.data.cam_xpos[cam]
            centre-=optical@cv2.Rodrigues(rv)[0][:,2]*(self.size/2+.0005)
            if best is None or tv[2,0]<best[0]:best=(tv[2,0],centre)
        if best is not None:self.target_estimate=best[1];self.visible=True

    def render(self,camera='pickup_front'):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,480,640)
        self.renderer.update_scene(self.data,camera=camera);rgb=self.renderer.render()
        if camera=='pickup_front':
            rgb=cv2.remap(rgb,self.mapx,self.mapy,cv2.INTER_LINEAR,borderValue=(100,100,100));self.last_rgb=rgb
        return rgb

    def _obs(self):
        q=self.joints()/[20,80,82,95,180,100];v=self.data.qvel[self.dadr]
        # Goal memory is last real image detection, never simulator object state.
        relative=self.target_estimate-self.ee();relative[:2]=self.planar_R.T@relative[:2]
        ee=self.ee();ee[:2]=self.planar_R.T@ee[:2]
        return np.r_[q,v,relative,float(self.visible),ee].astype(np.float32)

    def _contacts(self):
        box=self.model.body('pickup_box_1').id;fixed=self.model.body('so101/gripper').id;moving=self.model.body('so101/moving_jaw_so101_v1').id
        touched=set()
        for c in self.data.contact:
            a,b=self.model.geom_bodyid[[c.geom1,c.geom2]]
            if a==box and b in (fixed,moving):touched.add(int(b))
            if b==box and a in (fixed,moving):touched.add(int(a))
        return fixed in touched and moving in touched

    def step(self,action):
        action=np.asarray(action,float)
        if action.shape!=(9,) or not np.all(np.isfinite(action)):raise ValueError('Expected real LeKiwi nine-value action')
        # Parked base stage: reject driving rather than silently pretending to simulate whole-body control.
        if np.max(np.abs(action[6:]))>1e-8:raise ValueError('Pickup curriculum requires zero base velocity')
        q=self.joints();target=np.clip(action[:6],self.limits[:,0],self.limits[:,1]);target=q+np.clip(target-q,[-2]*5+[-5],[2]*5+[5])
        self.data.ctrl[self.act]=self.to_model(target)
        for _ in range(50):mujoco.mj_step(self.model,self.data)
        self.steps+=1
        if self.steps%2==0:self._detect()
        box=self.data.body('pickup_box_1').xpos.copy();distance=float(np.linalg.norm(self.ee()-box));lift=float(box[2]-self.initial_z);bilateral=self._contacts()
        self.hold=self.hold+1 if lift>.04 and bilateral else 0
        wrong=any(np.linalg.norm(self.data.body(f'pickup_box_{k}').xpos-self.baseline_positions[k])>.025 for k in (2,3))
        success=self.hold>=10
        reward=10*(self.previous_distance-distance)-.01+.2*bilateral+5*max(0,lift)
        if success:reward+=10
        if wrong:reward-=5
        self.previous_distance=distance
        return self._obs(),float(reward),bool(success or wrong),self.steps>=200,self._info(success,wrong)

    def _info(self,success=False,wrong=False):
        return {'success':success,'wrong_object_moved':wrong,'target_visible':self.visible,
                'lift_m':float(self.data.body('pickup_box_1').xpos[2]-getattr(self,'initial_z',self.size/2)),
                'bilateral_grasp':self._contacts(),'steps':self.steps,'approach_yaw_deg':float(getattr(self,'approach_yaw',0)*180/np.pi)}
    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None
