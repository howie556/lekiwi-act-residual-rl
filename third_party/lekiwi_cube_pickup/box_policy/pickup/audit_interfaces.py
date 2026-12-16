"""Audit local hardware interface/calibration without opening a serial port."""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from box_policy.pickup.build import ROOT,CALIB,hardware_limits,NAMES,OFFICIAL
from box_policy.pickup.env import PickupEnv
from lerobot.robots.lekiwi import LeKiwi,LeKiwiConfig

robot=LeKiwi(LeKiwiConfig(port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',id='my_lekiwi',cameras={},use_degrees=True,max_relative_target=2.))
q=np.array([0,20,-10,30,-20,60.]);encoded=robot.bus._unnormalize({i+1:float(v) for i,v in enumerate(q)})
decoded=robot.bus._normalize(encoded);back=np.array([decoded[i+1] for i in range(6)])
assert np.max(np.abs(back[:5]-q[:5]))<=360/4095+.0001
assert abs(back[5]-q[5])<.1
assert np.max(np.abs(PickupEnv.from_model(PickupEnv.to_model(q))-q))<1e-8
files=['assignment3/demo_pool.py','course/ros_ws/src/lekiwi_ros/lekiwi_ros/robot_node.py','course/ros_ws/src/lekiwi_ros/lekiwi_ros/leader_node.py','assignment4/real_base_node.py','assignment4/config/camera_intrinsics.yaml']
manifest={'hardware_io_performed':False,'robot_id':'my_lekiwi','leader_id':'my_leader_arm','follower_standalone_id':'my_follower_arm','port':robot.config.port,'action_names':list(robot.action_features),'joint_order':list(NAMES),'hardware_degree_percent_limits':hardware_limits().tolist(),'calibration_file':str(CALIB),'calibration_sha256':hashlib.sha256(CALIB.read_bytes()).hexdigest(),'manufacturer_model':str(OFFICIAL),'manufacturer_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'box_policy/vendor/SO-ARM100',text=True).strip(),'mount':json.loads((ROOT/'box_policy/pickup/mount.json').read_text()),'hardware_control':{'arm_mode':'position','wheel_mode':'velocity','servo_P':16,'servo_I':0,'servo_D':32,'pickup_control_hz':10,'max_arm_target_step_deg':2,'base_parked_for_pickup':True},'reviewed_source_hashes':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},'roundtrip_encoder_max_arm_error_deg':float(np.max(np.abs(back[:5]-q[:5]))),'unverified':['arm joint zero offsets relative to manufacturer MJCF','mount height and orientation on physical robot','gripper percent-to-angle mapping','mass, friction, compliance, and motor dynamics','reach at actual approached base pose'],'pickup_policy_validated':False}
out=ROOT/'box_policy/runs/pickup';out.mkdir(parents=True,exist_ok=True);(out/'interface_audit.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
