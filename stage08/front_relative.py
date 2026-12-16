"""Front-camera RELATIVE placement measurement (real only): with the held cube hovering over the target, detect both ArUco
markers, project the held one onto the plane at the in-hand cube height (FK) and the target one onto the table-cube plane, and
return target - held (xy, m). Extrinsic bias largely cancels because both markers are seen by the same camera at nearby pixels."""
import cv2, numpy as np
from stage08.real_cube_pose import K, DIST, EXTRINSIC, EDGE, _DET


def ray_plane(px, zc, extr=EXTRINSIC, edge=EDGE):
    u = cv2.undistortPoints(np.array([[px]], float), K, DIST).ravel()
    pr, yr = np.radians(extr['pitch_deg']), np.radians(extr['yaw_deg'])
    opt = np.array([np.cos(pr), 0, np.sin(pr)]); right = np.array([0, -1., 0]); down = np.array([np.sin(pr), 0, -np.cos(pr)])
    Rz = np.array([[np.cos(yr), -np.sin(yr), 0], [np.sin(yr), np.cos(yr), 0], [0, 0, 1]])
    d = (u[0]*right + u[1]*down + opt) @ Rz.T; c = np.array(extr['pos'], float)
    hit = c + (zc - c[2])/d[2]*d; h = d[:2]/np.linalg.norm(d[:2])
    return hit[:2] + h*edge/2          # side-face marker -> cube centre (push half an edge along the view)


def relative(front_rgb, hand_xyz, target_xy):
    """-> (target - held) xy in metres, or None if the two cubes are not both found."""
    g = cv2.cvtColor(np.asarray(front_rgb), cv2.COLOR_RGB2GRAY); c, ids, _ = _DET.detectMarkers(g)
    if ids is None or len(c) < 2: return None
    P = [cc.reshape(4, 2).mean(0) for cc in c]
    held = min(range(len(P)), key=lambda i: np.linalg.norm(ray_plane(P[i], hand_xyz[2]) - hand_xyz[:2]))
    rest = [i for i in range(len(P)) if i != held]
    tgt = min(rest, key=lambda i: np.linalg.norm(ray_plane(P[i], EDGE/2) - target_xy))
    hp, tp = ray_plane(P[held], hand_xyz[2]), ray_plane(P[tgt], EDGE/2)
    if np.linalg.norm(hp - hand_xyz[:2]) > .04 or np.linalg.norm(tp - target_xy) > .04: return None
    return tp - hp
