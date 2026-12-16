"""MuJoCo approach task. Policy observations come from rendered ArUco detections."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import json
import sys
from pathlib import Path
import cv2
import gymnasium as gym
import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'assignment4_course'))
# Extend the course builder before compilation without changing the course repository.
import types
course_source = (ROOT/'assignment4_course/lekiwi_sim/simulator.py').read_text()
course_source = course_source.replace('        return spec.compile()', '        if MODEL_HOOK is not None:\n            MODEL_HOOK(spec)\n        return spec.compile()')
course_module = types.ModuleType('box_policy.course_sim')
course_module.__file__ = str(ROOT/'assignment4_course/lekiwi_sim/simulator.py')
course_module.MODEL_HOOK = None
exec(compile(course_source, course_module.__file__, 'exec'), course_module.__dict__)
LeKiwiSim = course_module.LeKiwiSim
_look_at = course_module._look_at

ACTION_NAMES = ['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos',
                'wrist_roll.pos','gripper.pos','x.vel','y.vel','theta.vel']
LOW = np.array([-115,-100,-90,-100,-100,0,-.12,-.12,-25], np.float32)
HIGH = np.array([115,90,95,100,160,100,.12,.12,25], np.float32)


def load_config(path=None):
    return json.loads(Path(path or ROOT/'box_policy/config.json').read_text())


class BoxSim(LeKiwiSim):
    config = None

    @staticmethod
    def add_boxes(spec):
        cfg = BoxSim.config
        half = cfg['box_size_m']/2
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,cfg['dictionary']))
        for marker_id in cfg['marker_ids']:
            body = spec.worldbody.add_body(name=f'box_{marker_id}',pos=[1,0,half])
            body.add_freejoint(name=f'box_{marker_id}_free')
            body.add_geom(name=f'box_{marker_id}_solid',type=mujoco.mjtGeom.mjGEOM_BOX,
                          size=[half]*3,mass=.08,rgba=[.65,.65,.65,1],contype=1,conaffinity=7)
            # White-backed cards on all four vertical faces; identity follows marker ID, not colour.
            pixels=256; image=np.full((pixels,pixels),255,np.uint8)
            image[32:224,32:224]=cv2.aruco.generateImageMarker(dictionary,marker_id,192)
            texture=spec.add_texture(name=f'tag_{marker_id}',type=mujoco.mjtTexture.mjTEXTURE_2D,
                                     width=pixels,height=pixels,nchannel=3)
            texture.data=np.repeat(image[:,:,None],3,axis=2).tobytes()
            material=spec.add_material(name=f'tagmat_{marker_id}')
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]=texture.name
            card=cfg['marker_size_m']*pixels/192
            for face,normal in enumerate(([1,0,0],[-1,0,0],[0,1,0],[0,-1,0])):
                normal=np.array(normal,float);right=np.cross([0,0,1],normal)
                rotation=np.column_stack([right,[0,0,1],normal]);quat=np.zeros(4)
                mujoco.mju_mat2Quat(quat,rotation.ravel())
                body.add_geom(name=f'tag_{marker_id}_{face}',type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=normal*(half+.0006),quat=quat,size=[card/2,card/2,.0005],
                              material=material.name,contype=0,conaffinity=0,mass=0)
        intr=yaml.safe_load((ROOT/cfg['camera_intrinsics']).read_text())
        K=np.array(intr['camera_matrix']['data']).reshape(3,3)
        mount=json.loads((ROOT/cfg['camera_mount']).read_text());pitch=np.radians(mount['pitch_up_deg'])
        # Course base model: forward +Y, left -X, up +Z.
        xyz=mount['translation_m'];pos=np.array([-xyz[1],xyz[0],xyz[2]])
        camera=spec.camera('front');camera.pos=pos
        camera.quat=_look_at(pos,pos+[0,np.cos(pitch),np.sin(pitch)])
        camera.fovy=float(np.degrees(2*np.arctan(intr['image_height']/(2*K[1,1]))))
        # Exact off-centre intrinsics are applied through image warping below.
        # The course builder compiles after this hook returns.


class ApproachEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':10}

    def __init__(self,config_path=None,render_mode=None):
        self.cfg=load_config(config_path);BoxSim.config=self.cfg
        course_module.MODEL_HOOK=BoxSim.add_boxes
        self.sim=BoxSim(scene='empty',control_dt=self.cfg['control_dt'])
        self.render_mode=render_mode
        self.action_space=gym.spaces.Box(LOW,HIGH,dtype=np.float32)
        # 9 proprioceptive values, target-ID one-hot, then [visible,x,y,z] per ID.
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(24,),np.float32)
        self.detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,self.cfg['dictionary'])))
        intr=yaml.safe_load((ROOT/self.cfg['camera_intrinsics']).read_text())
        self.K=np.array(intr['camera_matrix']['data'],float).reshape(3,3)
        self.D=np.array(intr['distortion_coefficients']['data'],float)
        mount=json.loads((ROOT/self.cfg['camera_mount']).read_text())
        pitch=np.radians(mount['pitch_up_deg'])
        forward=np.array([np.cos(pitch),0,np.sin(pitch)])
        self.R_base_optical=np.column_stack([[0,-1,0],np.cross(forward,[0,-1,0]),forward])
        self.t_base_camera=np.array(mount['translation_m'])
        w,h=intr['image_width'],intr['image_height'];self.width=w;self.height=h
        # Render ideal pinhole, then map raw distorted camera pixels into that image.
        fy=self.K[1,1];self.render_K=np.array([[fy,0,w/2],[0,fy,h/2],[0,0,1.]])
        yy,xx=np.indices((h,w),dtype=np.float32)
        pts=np.stack([xx,yy],axis=-1).reshape(-1,1,2)
        normalized=cv2.undistortPoints(pts,self.K,self.D).reshape(h,w,2)
        self.mapx=(normalized[:,:,0]*fy+w/2).astype(np.float32)
        self.mapy=(normalized[:,:,1]*fy+h/2).astype(np.float32)
        self.last_frame=None;self.steps=0;self.hold=0;self.previous_distance=None

    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.sim.reset();self.steps=0;self.hold=0
        self.target_id=int((options or {}).get('target_id',self.cfg.get('fixed_target_id',self.np_random.choice(self.cfg['marker_ids']))))
        self.sim.set_base_pose(0,0,float(self.cfg.get('start_heading_deg',0) if self.cfg.get('layout') in ('fixed','shuffled') else self.np_random.uniform(-15,15)))
        positions=[]
        shuffled_slots=np.asarray((options or {}).get('shuffle_slots',self.np_random.permutation(len(self.cfg['marker_ids']))))
        if sorted(shuffled_slots.tolist())!=list(range(len(self.cfg['marker_ids']))):raise ValueError('Invalid shuffle permutation')
        for index,marker_id in enumerate(self.cfg['marker_ids']):
            if self.cfg.get('layout')=='shuffled':
                slot=self.cfg['marker_ids'][int(shuffled_slots[index])]
                pos=np.asarray(self.cfg['fixed_box_positions_m'][str(slot)],float)
            elif self.cfg.get('layout')=='fixed':
                pos=np.asarray(self.cfg['fixed_box_positions_m'][str(marker_id)],float)
            else:
                for _ in range(100):
                    pos=self.np_random.uniform([.65,-.65],[1.5,.65])
                    if all(np.linalg.norm(pos-other)>.30 for other in positions):break
            positions.append(pos)
            joint=self.sim.model.joint(f'box_{marker_id}_free');adr=joint.qposadr[0]
            self.sim.data.qpos[adr:adr+3]=[*pos,self.cfg['box_size_m']/2]
            self.sim.data.qpos[adr+3:adr+7]=[1,0,0,0]
        arm=self.cfg['arm_pose_deg_percent'];self.sim.set_command(arm=arm,base=[0,0,0])
        self.sim.data.qpos[self.sim._arm_qpos]=self.sim._arm_to_model(arm)
        self.sim.data.ctrl[self.sim._arm_ctrl]=self.sim._arm_to_model(arm)
        mujoco.mj_forward(self.sim.model,self.sim.data)
        self.sim.step(3)
        self.previous_distance=self._distance();self.progress_window=[]
        observation=self._observation()
        if self.cfg.get('require_all_visible_at_start', False) and len(self.detections)!=len(self.cfg['marker_ids']):
            if self.cfg.get('layout') in ('fixed','shuffled'):raise RuntimeError(f'Fixed scene camera cannot see all IDs: {sorted(self.detections)}')
            attempt=int((options or {}).get('_visibility_attempt',0))
            if attempt>=30:raise RuntimeError('Could not generate an all-visible camera layout')
            return self.reset(seed=None,options={'target_id':self.target_id,'_visibility_attempt':attempt+1})
        return observation,self._info()

    def _target_local(self):
        world=self.sim.data.body(f'box_{self.target_id}').xpos
        return self.sim.world_to_base(world)

    def _distance(self):
        return float(np.linalg.norm(self._target_local()[:2]-[self.cfg['stand_off_m'],0]))

    def render(self):
        ideal=self.sim.get_image('front',self.width,self.height)
        self.last_frame=cv2.remap(ideal,self.mapx,self.mapy,cv2.INTER_LINEAR,borderValue=(100,100,100))
        return self.last_frame

    def _observation(self):
        state=self.sim.get_state();image=self.render();corners,ids,_=self.detector.detectMarkers(image)
        detections={}
        size=self.cfg['marker_size_m'];h=size/2
        obj=np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]],float)
        if ids is not None:
            for c,marker_id in zip(corners,ids.ravel()):
                if marker_id not in self.cfg['marker_ids']:continue
                ok,rv,tv=cv2.solvePnP(obj,c.reshape(4,2).astype(float),self.K,self.D,flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok and tv[2,0]>0:
                    point=self.R_base_optical@tv.ravel()+self.t_base_camera
                    # Marker face -> box centre using known rigid offset.
                    normal=self.R_base_optical@cv2.Rodrigues(rv)[0][:,2]
                    point-=normal*(self.cfg['box_size_m']/2+.0011)
                    if marker_id not in detections or tv[2,0]<detections[marker_id][0]:detections[int(marker_id)]=(tv[2,0],point)
        self.detections={k:v[1] for k,v in detections.items()}
        arm=np.array(state['arm_position'])/np.array([115,100,95,100,160,100])
        base=np.array(state['base_velocity'])/np.array(self.cfg['base_limits'])
        onehot=[float(k==self.target_id) for k in self.cfg['marker_ids']]
        features=[]
        for k in self.cfg['marker_ids']:features.extend([1.,*self.detections[k]] if k in self.detections else [0.,0.,0.,0.])
        return np.r_[arm,base,onehot,features].astype(np.float32)

    def step(self,action):
        a=np.asarray(action,np.float32)
        if a.shape!=(9,) or not np.all(np.isfinite(a)):raise ValueError('Expected nine finite actions')
        a=np.clip(a,LOW,HIGH)
        # Stage 1 keeps arm at the transport pose; interface stays nine-dimensional.
        a[:6]=self.cfg['arm_pose_deg_percent']
        self.sim.set_command(arm=a[:6],base=a[6:]);self.sim.step();self.steps+=1
        distance=self._distance();speed=np.linalg.norm(self.sim.get_state()['base_velocity'][:2])
        ready=distance<.055 and speed<.025
        self.hold=self.hold+1 if ready else 0
        success=self.hold*self.cfg['control_dt']>=self.cfg['hold_seconds']
        collision=any(np.linalg.norm(self.sim.world_to_base(self.sim.data.body(f'box_{k}').xpos)[:2])<.20 for k in self.cfg['marker_ids'])
        reward=8*(self.previous_distance-distance)-.02-.01*float(np.sum((a[6:]/self.cfg['base_limits'])**2))
        reward+=.2 if ready else 0
        reward+=10 if success else 0
        reward-=5 if collision else 0
        # Penalize idle or local circling only outside the successful waiting region.
        displacement = self.previous_distance-distance
        self.progress_window.append(displacement)
        self.progress_window=self.progress_window[-20:]
        if distance>.055:
            if speed<.015:reward-=.03
            if len(self.progress_window)==20 and sum(self.progress_window)<.01:reward-=.05
        self.previous_distance=distance
        obs=self._observation()
        return obs,float(reward),bool(success or collision),self.steps>=self.cfg['max_steps'],self._info(success,collision)

    def _info(self,success=False,collision=False):
        return {'target_id':self.target_id,'distance_to_standoff_m':self._distance(),'success':success,'collision':collision}

    def expert(self):
        # Uses the same detected features available to a real camera policy.
        a=np.r_[self.cfg['arm_pose_deg_percent'],0.,0.,0.].astype(np.float32)
        if self.target_id not in self.detections:
            a[8]=15.;return a
        x,y,_=self.detections[self.target_id];error=np.array([x-self.cfg['stand_off_m'],y])
        a[6:8]=np.clip(error*.8,-.10,.10)
        if np.linalg.norm(error)<.025:a[6:]=0
        return a

    def close(self):self.sim.close()
