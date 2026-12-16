"""Workspace paths. Everything machine-specific resolves through here.

LEKIWI_WORKSPACE  folder holding so101_real_datasets/, runs/ (ACT checkpoints) and shared lock folders
                  (default: the parent folder of this repository).
"""
import os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
THIRD_PARTY = REPO / 'third_party' / 'lekiwi_cube_pickup'


def WS(rel=''):
    root = Path(os.environ.get('LEKIWI_WORKSPACE', REPO.parent))
    return root / rel if rel else root


def setup_sys_path():
    for p in (THIRD_PARTY, REPO / 'capture', REPO / 'tools'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
