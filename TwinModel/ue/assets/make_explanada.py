"""SimDrive: tileable texture of the Explanada de España's wave mosaic (Alicante).

Bands of red, cream and black marble tesserae that undulate along the promenade. The tile is
TILE_M metres square and repeats seamlessly; the bands run at the promenade's bearing (27 deg
north of east, i.e. the integer direction (2, 1) in model xy) so the planar metric UVs of the
twin's meshes need no rotation. Writes T_Explanada_D.png next to this file (2048 px):

    C:\\Carla\\carla-digitaltwins\\.venv\\Scripts\\python.exe ue\\assets\\make_explanada.py

The baker imports it (twin_materials.TEXTURE_IMPORTS) and the "promenade" material uses it
with Scale X/Y = 1 / TILE_M.
"""
from pathlib import Path

import numpy as np
from PIL import Image

TILE_M = 8.0
PX = 2048
TESSERA_M = 0.045
COLOURS = np.array([(150, 34, 30), (228, 212, 178), (38, 34, 32), (228, 212, 178)], dtype=float)  # red, cream, black, cream

rng = np.random.default_rng(7)
# texture coordinates in tile units; texture v grows with -y (the meshes' uv = (x, -y))
u = (np.arange(PX) + 0.5) / PX
uu, vv = np.meshgrid(u, u)
x, y = uu, -vv
# bands across the normal (1, -2)·... : normal to the promenade direction (2, 1) is (-1, 2);
# two periods of the integer normal (-2, 4) per tile = sqrt(20) = 4.47 band periods, i.e. four
# colour bands of ~0.45 m each
phase = (-2 * x + 4 * y)
# the undulation along the promenade: one wave per (2, 1) step (wavelength TILE_M / sqrt(5))
along = (2 * x + 1 * y)
phase = phase + 0.22 * np.sin(2 * np.pi * along) + 0.06 * np.sin(2 * np.pi * 2 * along + 1.3)
# cream dominates: red 20 %, cream 30 %, black 20 %, cream 30 % of each period
band = np.searchsorted(np.array([0.2, 0.5, 0.7, 1.0]), phase % 1.0, side="right").clip(0, 3)
# tesserae: a square grid of small stones with grout, each stone slightly different
n_t = int(round(TILE_M / TESSERA_M))
ti, tj = np.floor(uu * n_t).astype(int) % n_t, np.floor(vv * n_t).astype(int) % n_t
fu, fv = (uu * n_t) % 1.0, (vv * n_t) % 1.0
grout = (fu < 0.09) | (fv < 0.09)
jitter = rng.normal(0, 9, size=(n_t, n_t, 3))
img = COLOURS[band] + jitter[ti, tj]
img = np.where(grout[..., None], img * 0.72 + 20, img)
img += rng.normal(0, 3, size=img.shape)
out = Path(__file__).with_name("T_Explanada_D.png")
Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(out)
print(out, img.shape)
