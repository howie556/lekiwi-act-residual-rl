"""Manufacturer SO-101 arm attached to the course LeKiwi base; no hardware I/O."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OFFICIAL=ROOT/'box_policy/vendor/SO-ARM100/Simulation/SO101/so101_new_calib.xml'
COURSE=ROOT/'assignment4_course/models/LeKiwi-sim/mjcf_lcmm_robot.xml'
NAMES=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
CALIB=ROOT/'calibration/my_lekiwi.json'


def hardware_limits():
    calibration=json.loads(CALIB.read_text());limits=[]
    for name in NAMES[:5]:
        c=calibration['arm_'+name];half=(c['range_max']-c['range_min'])*180/4095
        limits.append([-half,half])
    limits.append([0,100]);return np.array(limits,float)


def make_model(cube_size=.035):
    spec=mujoco.MjSpec.from_file(str(COURSE))
    old_root=spec.body('Base_08q-v1')
    # Remove references before deleting the old arm subtree.
    for actuator in list(spec.actuators):
        if actuator.name in ('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll','Jaw'):
            spec.delete(actuator)
    for exclude in list(spec.excludes):
        spec.delete(exclude)
    spec.delete(old_root)
    spec.option.timestep=.002;spec.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.delete(spec.joint('base_free'))  # pickup stage: parked base; navigation is a separate policy
    base=spec.body('base_plate_layer1-v5-1');base.alt.type=mujoco.mjtOrientation.mjORIENTATION_QUAT;base.quat=[np.cos(-np.pi/4),0,0,np.sin(-np.pi/4)]
    # Nominal mounting transform, matching robot-forward +x; not a surveyed physical mount.
    mounting=json.loads((ROOT/'box_policy/pickup/mount.json').read_text())
    mx,my,mz=mounting['arm_mount_base_frame_m']
    site=base.add_site(name='so101_mount',pos=[-my,mx,mz],quat=[np.cos(np.pi/4),0,0,np.sin(np.pi/4)],size=[.002]*3)
    arm=mujoco.MjSpec.from_file(str(OFFICIAL))
    # Convex collision pieces stay as in manufacturer description.
    for geom in arm.geoms:
        if geom.group==3:
            geom.contype=4;geom.conaffinity=1
            geom.friction=[1.2,.02,.001];geom.condim=4
            geom.solref=[.004,1.];geom.solimp=[.99,.999,.001,.5,2.]
    # Whole-part convex gripper hulls create spurious contacts across concavities.
    # Explicit fingertip pads approximate the gripping surfaces; dimensions remain unmeasured.
    for body_name in ('gripper','moving_jaw_so101_v1'):
        for geom in arm.body(body_name).geoms:
            if geom.group==3:geom.contype=0;geom.conaffinity=0
    for body_name,pos,half in [('gripper',[-.014,0,-.075],[.006,.009,.025]),
                               ('moving_jaw_so101_v1',[0,-.055,.0189],[.006,.025,.009])]:
        arm.body(body_name).add_geom(name=body_name+'_contact_pad',type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=pos,size=half,rgba=[.2,.8,.2,.4],group=3,mass=0,
                                    contype=4,conaffinity=1,friction=[1.2,.02,.001],condim=4,
                                    solref=[.004,1.],solimp=[.99,.999,.001,.5,2.])
    limits=hardware_limits()
    for i,name in enumerate(NAMES[:5]):
        joint=arm.joint(name);bound=np.radians(limits[i]);joint.range=[max(joint.range[0],bound[0]),min(joint.range[1],bound[1])]
        arm.actuator(name).ctrlrange=joint.range
    # Mark grasp frame and finger axes from the manufacturer's existing frame.
    arm.body('gripper').add_site(name='grasp_center',pos=[.0071,-.000218121,-.090],quat=[.70710678,0,.70710678,0],size=[.003]*3,rgba=[0,1,0,1])
    arm.site('gripperframe').rgba=[1,.1,.8,1];arm.site('gripperframe').size=[.004]*3
    # Manufacturer nominal torque, derated by the locally recorded gripper Torque_Limit=500/1000.
    arm.actuator('gripper').forcerange=[-1.675,1.675]
    spec.attach(arm,prefix='so101/',site=site)
    for body_name in ('target_block',):
        b=spec.body(body_name)
        if b is not None:b.pos=[0,4,.1]
    # Boxes can actually fall, slide and lift: no weld/equality grasp shortcuts.
    for marker_id,y in ((1,0.),(2,.15),(3,-.15)):
        body=spec.worldbody.add_body(name=f'pickup_box_{marker_id}',pos=[.30,y,cube_size/2])
        body.add_freejoint(name=f'pickup_box_{marker_id}_free')
        body.add_geom(name=f'pickup_box_{marker_id}_geom',type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[cube_size/2]*3,mass=.025,friction=[1.2,.02,.001],condim=4,
                      rgba=[.7,.7,.7,1],contype=1,conaffinity=5,solref=[.004,1.],solimp=[.99,.999,.001,.5,2.])
    spec.worldbody.add_light(pos=[.5,-.5,1.5],dir=[-.2,.1,-1])
    from box_policy.env import _look_at
    spec.worldbody.add_camera(name='pickup_overview',pos=[.75,-.65,.6],quat=_look_at([.75,-.65,.6],[.25,0,.12]))
    # Same calibrated front camera and nominal mount used by Assignment 4.
    mount=json.loads((ROOT/'assignment4/config/real_camera_mount.json').read_text())
    xyz=mount['translation_m'];pitch=np.radians(mount['pitch_up_deg'])
    pos=np.array([-xyz[1],xyz[0],xyz[2]])
    import yaml
    intr=yaml.safe_load((ROOT/'assignment4/config/camera_intrinsics.yaml').read_text())
    K=np.array(intr['camera_matrix']['data']).reshape(3,3)
    base.add_camera(name='pickup_front',pos=pos,quat=_look_at(pos,pos+[0,np.cos(pitch),np.sin(pitch)]),
                    fovy=float(np.degrees(2*np.arctan(480/(2*K[1,1])))))
    spec.visual.global_.offwidth=1280;spec.visual.global_.offheight=960
    # Printed patterns are textures, not hidden object-state observations.
    import cv2
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for marker_id in (1,2,3):
        pixels=128;picture=np.full((pixels,pixels),255,np.uint8)
        picture[16:112,16:112]=cv2.aruco.generateImageMarker(dictionary,marker_id,96)
        texture=spec.add_texture(name=f'pickup_tagtex_{marker_id}',type=mujoco.mjtTexture.mjTEXTURE_2D,width=pixels,height=pixels,nchannel=3)
        texture.data=np.repeat(picture[:,:,None],3,axis=2).tobytes()
        material=spec.add_material(name=f'pickup_tagmat_{marker_id}');material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]=texture.name
        body=spec.body(f'pickup_box_{marker_id}')
        for face,normal in enumerate(([1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1])):
            normal=np.array(normal,float);up=np.array([0,1,0]) if face==4 else np.array([0,0,1])
            right=np.cross(up,normal);quat=np.zeros(4);mujoco.mju_mat2Quat(quat,np.column_stack([right,up,normal]).ravel())
            body.add_geom(name=f'pickup_tag_{marker_id}_{face}',type=mujoco.mjtGeom.mjGEOM_BOX,pos=normal*(cube_size/2+.0003),quat=quat,
                          size=[cube_size*.45,cube_size*.45,.0002],material=material.name,contype=0,conaffinity=0,mass=0)
    model=spec.compile()
    return model


if __name__=='__main__':
    m=make_model();d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    print('Hybrid model compiled:',m.nq,'qpos',m.nu,'actuators')
    print('Calibrated hardware action limits:',hardware_limits().tolist())
