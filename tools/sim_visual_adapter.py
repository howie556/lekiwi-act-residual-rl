"""Executable CPU visual domain adaptation for Claude's MuJoCo StackEnv."""

from __future__ import annotations

import cv2
import mujoco
import numpy as np


def apply_visual_domain_adaptation(env, *, floor_rgba=(0.22, 0.22, 0.21, 1.0), sky_gray: int = 195) -> None:
    """Adapt StackEnv lighting, floor, skybox, arm color, and spare cube visibility to match real SO-101 dual cameras."""
    m = env.model
    m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
    m.vis.headlight.diffuse[:] = [0.65, 0.65, 0.65]
    if m.nlight > 0:
        m.light_ambient[:] = [0.25, 0.25, 0.25]

    # Floor (matid=0 only; preserve ArUco textures on cubes!)
    if m.nmat > 0:
        m.mat_texid[0, :] = -1
        m.mat_reflectance[0] = 0.0
        m.mat_shininess[0] = 0.0
        m.mat_rgba[0] = list(floor_rgba)
    m.geom_rgba[0] = list(floor_rgba)

    # Neutral bright indoor skybox
    for tid in range(m.ntex):
        if m.tex_type[tid] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            adr = m.tex_adr[tid]
            sz = m.tex_height[tid] * m.tex_width[tid] * m.tex_nchannel[tid]
            m.tex_data[adr : adr + sz] = sky_gray

    # Matte dark grey/black SO-101 arm + hide green contact pads
    for g in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "contact_pad" in gname:
            m.geom_rgba[g, 3] = 0.0
        elif gname.startswith("so101/") and "pickup_box" not in gname:
            m.geom_rgba[g] = [0.16, 0.16, 0.17, 1.0]
            m.geom_matid[g] = -1

    # Hide 3rd spare cube
    if hasattr(env, "box_geoms") and 3 in env.box_geoms:
        for g in env.box_geoms[3]:
            m.geom_rgba[g, 3] = 0.0

    # Center wrist camera
    wcam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_rgb")
    if wcam >= 0:
        m.cam_pos[wcam] = [-0.025, 0.0, -0.045]
        m.cam_fovy[wcam] = 72.0
