"""The whole command line with stand-ins for the graphics card, the model and the depth network: python fly_without_card.py FLIGHT.json [options]"""
import runpy
import sys
import types
from pathlib import Path

import cv2
import numpy as np


class Model:
    def __init__(self, prompts):
        pass

    def paint(self, prompts, w, h, steps, seed):
        return cv2.resize(np.random.default_rng(seed).integers(40, 210, (6, 4, 3), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)

    def repaint(self, picture, prompts, w, h, start, steps, seed, unknown=None):
        return picture

    def refine(self, picture, shape, prompts, w, h, start, steps, seed, until=0.7):
        return picture


torch, model, depth = (types.ModuleType(name) for name in ("torch", "ideogram_deforum.model", "ideogram_deforum.depth"))
torch.cuda = types.SimpleNamespace(is_available=lambda: True)
model.Ideogram, depth.Depth = Model, lambda: lambda picture: np.full(picture.shape[:2], 0.5, np.float32)
sys.modules.update({module.__name__: module for module in (torch, model, depth)})
sys.path.insert(0, str(Path(__file__).parents[1]))
runpy.run_module("ideogram_deforum", run_name="__main__", alter_sys=True)
