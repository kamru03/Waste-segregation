"""Waste segregation conveyor - parametric model (mm). Z up, belt runs along +X.
pip install trimesh manifold3d rtree pyvista scipy networkx pillow ; python build_model.py"""
import os, numpy as np, trimesh, pyvista as pv
from trimesh.transformations import rotation_matrix as R
OUT = os.path.dirname(os.path.abspath(__file__))
U, D = trimesh.boolean.union, trimesh.boolean.difference

# ---- main dimensions ----
L, RR, BELT_T, BELT_W = 800, 30, 3, 150          # roller spacing, roller radius, belt
ZB, TOP = 400, 433                               # roller axis height, belt top height
PX, PZ, TILT = 890, 280, 35                      # tray pivot x / z, tilt angle (deg)
FOV_LONG, FOV_SHORT = 62, 49                     # camera lens field of view (deg)
X0, X1 = -33, 833                                # belt start / end

def box(x0, x1, y0, y1, z0, z1):
    return trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])
def cyl(x, z, r, y0, y1, n=64):
    c = trimesh.creation.cylinder(radius=r, height=y1 - y0, sections=n)
    c.apply_transform(R(np.pi/2, [1, 0, 0])); c.apply_translation([x, (y0+y1)/2, z]); return c
def frustum(cx, z0, a0, b0, z1, a1, b1):
    return trimesh.convex.convex_hull([[cx+s*a, t*b, z] for z, a, b in ((z0, a0, b0), (z1, a1, b1))
                                       for s in (-1, 1) for t in (-1, 1)])
def slot(r, w):   # stadium shape around both rollers
    return U([cyl(0, ZB, r, -w, w, 128), cyl(L, ZB, r, -w, w, 128), box(0, L, -w, w, ZB-r, ZB+r)])

P = {}   # name -> (mesh, colour)
P['base'] = (D([box(-25, 1120, -165, 165, 0, 30), box(415, 635, -130, 130, 12, 31)]), '#dcdcda')
P['belt'] = (D([slot(RR+BELT_T, BELT_W/2), slot(RR, BELT_W/2+1)]), '#2f2f31')
P['rollers'] = (U([cyl(x, ZB, RR, -75, 75, 128) for x in (0, L)] +
                  [cyl(x, ZB, 8, -112, 112) for x in (0, L)]), '#8c8f93')
rails = []
for s in (-1, 1):
    ya, yb = sorted((s*80, s*95))
    rails.append(box(-40, 840, ya, yb, 372, 445))
rails += [box(x, x+25, -81, 81, 385, 415) for x in (150, 388, 600)]      # ties inside the belt loop
P['side_rails'] = (D([U(rails)] + [cyl(x, ZB, 8, -100, 100) for x in (0, L)]), '#e6e6e4')
P['bearings'] = (D([U([cyl(x, ZB, 24, *sorted((s*95, s*110))) for x in (0, L) for s in (-1, 1)])] +
                   [cyl(x, ZB, 8, -120, 120) for x in (0, L)]), '#a9acb0')
P['legs'] = (trimesh.util.concatenate([box(x, x+25, *sorted((s*95, s*120)), 30, 435)
             for x in (30, 385, 640) for s in (-1, 1)]), '#e3cda8')
P['electronics_box'] = (D([U([box(65, 345, -90, 90, 30, 230), box(345, 370, -87, 87, 30, 227)]),
                           box(69, 341, -86, 86, 34, 226)]), '#cfd1d0')
# hopper, 70 mm clear above the belt so the camera can look underneath it
HX = 85
P['hopper'] = (D([U([frustum(HX, 535, 45, 55, 675, 110, 110), box(40, 130, -55, 55, 503, 536)]),
                  frustum(HX, 535, 41, 51, 676, 106.4, 106.4), box(44, 126, -51, 51, 502, 536)]), '#e9e9e7')
br = []
for s in (-1, 1):
    br += [box(70, 100, *sorted((s*95, s*110)), 385, 530), box(70, 100, *sorted((s*54, s*110)), 512, 530)]
P['hopper_brackets'] = (trimesh.util.concatenate([U(br[:2]), U(br[2:])]), '#dcdcda')
def bin_(x0, x1): return D([box(x0, x1, -92, 92, 30, 210), box(x0+4, x1-4, -88, 88, 34, 211)])
P['bin_blue'] = (bin_(679, 877), '#1f6fe0')
P['bin_green'] = (bin_(903, 1101), '#27a85a')
# tray supports stand in the gap between bins, so both bins slide out sideways
P['tray_supports'] = (trimesh.util.concatenate([
    D([U([box(880, 900, *sorted((s*95, s*120)), 30, PZ), cyl(PX, PZ, 14, *sorted((s*95, s*120)))]),
       cyl(PX, PZ, 5.2, -130, 130)]) for s in (-1, 1)]), '#d3d4d4')
P['servo'] = (U([box(880, 900, 119.5, 160, PZ-28, PZ+12), box(877, 903, 128, 131, PZ-36, PZ+20)]), '#3a3d42')
P['tray'] = (U([box(PX-90, PX+90, -75, 75, PZ+7, PZ+12),
                box(PX-90, PX+90, -75, -70, PZ+7, PZ+32), box(PX-90, PX+90, 70, 75, PZ+7, PZ+32),
                cyl(PX, PZ, 5, -121, 121)] +
               [U([cyl(PX, PZ, 11, y, y+12), box(PX-11, PX+11, y, y+12, PZ, PZ+8)]) for y in (-66, 54)]), '#f1f1ef')

# ---- camera placement: search for the pose that sees most of the belt ----
belt_pts = np.array([[x, y, TOP+.05] for x in np.linspace(X0+5, X1-5, 80) for y in np.linspace(-70, 70, 7)])
blockers = trimesh.util.concatenate([P[k][0] for k in ('hopper', 'hopper_brackets', 'side_rails')])
def seen(cam, pitch):
    v = belt_pts - cam
    f = np.array([-np.cos(pitch), 0, -np.sin(pitch)]); up = np.array([-np.sin(pitch), 0, np.cos(pitch)])
    d = v @ f
    ok = (d > 0) & (abs(v @ up) <= d*np.tan(np.radians(FOV_LONG/2))) & (abs(v[:, 1]) <= d*np.tan(np.radians(FOV_SHORT/2)))
    i = np.where(ok)[0]
    if len(i):
        n = np.linalg.norm(v[i], axis=1)
        loc, ray, _ = blockers.ray.intersects_location(np.repeat([cam], len(i), 0), v[i]/n[:, None])
        for p, r in zip(loc, ray):
            if np.linalg.norm(p-cam) < n[r]-.5: ok[i[r]] = False
    return ok
best = None
for h in range(250, 501, 50):
    for cx in range(400, 951, 50):
        a, b = (np.arctan2(h, cx-x) for x in (X0, X1))          # angles to belt start / end
        for pitch in {(a+b)/2, a+np.radians(FOV_LONG/2-1)}:
            ok = seen(np.array([cx, 0, TOP+h]), pitch); s = ok.mean()
            # highest position that still sees >=99%: steeper view, items hide each other less
            if best is None or s > best[0]+.005 and best[0] < .99 or s >= .99 and h > best[2]: best = (s, cx, h, pitch, ok)
cov, CX, CH, PITCH, ok = best
CAM = np.array([CX, 0., TOP+CH])
bx = belt_pts[ok][:, 0]
print(f'camera x={CX} height above belt={CH} pitch down={np.degrees(PITCH):.1f} coverage={cov:.1%} x-range {bx.min():.0f}..{bx.max():.0f}')
old = max(seen(np.array([400, 0, TOP+h]), np.pi/2).mean() for h in (250, 300, 350))
print(f'same lens mid-belt looking straight down at 250-350 mm: {old:.1%}')

# camera modelled looking along -X with lens tip at origin, then pitched down
cam = U([box(8, 38, -22, 22, -22, 22), box(37, 50, -8, 8, -8, 8)])
ln = trimesh.creation.cylinder(radius=13, height=14); ln.apply_transform(R(np.pi/2, [0, 1, 0])); ln.apply_translation([7, 0, 0])
cam = U([cam, ln]); cam.apply_transform(R(-PITCH, [0, 1, 0])); cam.apply_translation(CAM)
P['camera'] = (cam, '#26272a')
m = CAM + 50*np.array([np.cos(PITCH), 0, np.sin(PITCH)])         # back of camera mount
P['camera_mast'] = (U([box(m[0]-12, m[0]+13, 125, 150, 30, m[2]+18), box(m[0]-12, m[0]+13, 125, 150, m[2]-7, m[2]+18),
                       box(m[0]-12, m[0]+13, -14, 150, m[2]-7, m[2]+18)]), '#e6e6e4')

def tilted(deg):     # + = towards green, - = towards blue
    t = P['tray'][0].copy(); t.apply_transform(R(np.radians(deg), [0, 1, 0], [PX, 0, PZ])); return t

# ---- checks ----
for k, (g, _) in P.items(): assert g.is_watertight and g.volume > 0, k
names = list(P)
def clash(a, b):
    r = trimesh.boolean.intersection([a, b]); return 0 if r.is_empty else r.volume
for i, a in enumerate(names):
    for b in names[i+1:]:
        v = clash(P[a][0], P[b][0])
        if v > 1: print('  overlap', a, b, round(v))
for d in range(-TILT, TILT+1, 5):
    for k in names:
        if k not in ('tray', 'tray_supports', 'servo') and clash(tilted(d), P[k][0]) > .1: print('  TILT CLASH', d, k)
    s = clash(tilted(d), P['tray_supports'][0])
    if s > 1: print('  support clash', d, s)
for d in (-TILT, TILT):
    e = tilted(d).vertices; lo = e[e[:, 2].argmin()]; print('tilt', d, 'lip at x,z', lo[[0, 2]].round())

# ---- STL export ----
os.makedirs(f'{OUT}/parts', exist_ok=True)
for k, (g, _) in P.items(): g.export(f'{OUT}/parts/{k}.stl')
full = U([g for g, _ in P.values()])
full.merge_vertices(digits_vertex=3); full.update_faces(full.nondegenerate_faces())
full.export(f'{OUT}/waste_segregator_assembly.stl')
t = trimesh.load(f'{OUT}/waste_segregator_assembly.stl')
print('assembly watertight', t.is_watertight, 'size', t.extents.round(), 'bodies', [(b.bounds.round().tolist()) for b in t.split(only_watertight=False)])
e_ = trimesh.grouping.group_rows(t.edges_sorted, require_count=1); print('open edges', len(e_), t.vertices[t.edges_sorted[e_]][:6].round(3).tolist())

# ---- images ----
def scene(pl, deg=0, edges=True, only=None):
    for k, (g, c) in P.items():
        if only and k not in only: continue
        q = pv.wrap(tilted(deg) if k == 'tray' else g)
        pl.add_mesh(q, color=c, ambient=.5, diffuse=.6, specular=.1)
        if edges: pl.add_mesh(q.extract_feature_edges(35, boundary_edges=False, manifold_edges=False), color='#222222', line_width=2)
def item(pl, x, z, c, deg=0):
    b = pv.Cylinder(center=(x, 0, z), direction=(0, 1, 0), radius=18, height=70); pl.add_mesh(b, color=c)
def shot(name, pos, foc, par=None, deg=0, size=(2000, 1400), fn=None, only=None):
    pl = pv.Plotter(off_screen=True, window_size=size); pl.set_background('#f5f5f2')
    scene(pl, deg, only=only); fn and fn(pl)
    pl.camera_position = [pos, foc, (0, 0, 1)]
    if par: pl.enable_parallel_projection(); pl.camera.parallel_scale = par
    else: pl.camera.view_angle = 25
    pl.enable_anti_aliasing('ssaa'); pl.screenshot(f'{OUT}/images/{name}.png'); pl.close()
os.makedirs(f'{OUT}/images', exist_ok=True)
shot('01_overview', (1750, -2350, 1500), (545, 0, 400))
def fovlines(pl):
    for x in (bx.min(), bx.max()):       # sight lines to the first / last visible belt point, drawn in front
        pl.add_mesh(pv.Line(CAM - [0, 200, 0], (x, -200, TOP)), color='#e07000', line_width=5)
shot('02_side_view_camera_coverage', (545, -3000, 475), (545, 0, 475), 520, fn=fovlines)
for nm, d, bc in (('03_tilt_to_blue', -TILT, 'blue'), ('04_tilt_to_green', TILT, 'green')):
    shot(nm, (1650, -1150, 800), (880, 0, 260), deg=d, size=(1400, 1100))
pl = pv.Plotter(off_screen=True, window_size=(1050, int(1050*np.tan(np.radians(31))/np.tan(np.radians(24.5)))))
pl.set_background('#f5f5f2'); scene(pl, only=[k for k in P if k not in ('camera', 'camera_mast')])
for x, c in ((85, '#d9a441'), (300, '#7cc6e8'), (520, '#c0563b'), (740, '#8fbf5a')): item(pl, x, TOP+18, c)
f = np.array([-np.cos(PITCH), 0, -np.sin(PITCH)])
pl.camera_position = [CAM, CAM+500*f, (-np.sin(PITCH), 0, np.cos(PITCH))]; pl.camera.view_angle = FOV_LONG
pl.camera.clipping_range = (5, 5000); pl.screenshot(f'{OUT}/images/05_what_the_camera_sees.png'); pl.close()
