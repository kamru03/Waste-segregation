"""Digital-twin scene + simulation. Units mm, seconds. state is a pure function of time t (0..100)."""
import os, numpy as np, trimesh, pyvista as pv, manifold3d as m3
from trimesh.transformations import rotation_matrix as R, translation_matrix as T, scale_matrix as S
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOP, ZB, RB, L = 433, 400, 33, 800
PX, PZ, TILT = 890, 280, 35
PITCH = np.radians(50); CAM = np.array([950, 0, 883.]); VFOV = 62
KEY = np.array([-600., -1500., 2600.])      # key light direction, also used for the projected floor shadow
SHP = np.eye(4); SHP[0, 2], SHP[1, 2], SHP[2, 2], SHP[2, 3] = -KEY[0]/KEY[2], -KEY[1]/KEY[2], 0, .6
DUR, SPEED, X_DROP, G = 100., 55., 112., 1500.
IR_X, MOIST_X, IND_X = 118, 470, 585

def ss(a, b, t):
    x = np.clip((t-a)/(b-a), 0, 1); return x*x*(3-2*x)
def box(x0, x1, y0, y1, z0, z1): return trimesh.creation.box(bounds=[[x0, y0, z0], [x1, y1, z1]])
def cyl(p, axis, r, h, n=48):
    c = trimesh.creation.cylinder(radius=r, height=h, sections=n)
    if axis == 'y': c.apply_transform(R(np.pi/2, [1, 0, 0]))
    if axis == 'x': c.apply_transform(R(np.pi/2, [0, 1, 0]))
    c.apply_translation(p); return c
cat = trimesh.util.concatenate
U, D = trimesh.boolean.union, trimesh.boolean.difference
def lathe(prof, n=40): return trimesh.creation.revolve(np.array(prof, float), sections=n)
def lumpy(r, amp, seed, sub=4, sc=(1, 1, 1), freq=3.):
    s = trimesh.creation.icosphere(subdivisions=sub); v = s.vertices; g = np.random.default_rng(seed); d = np.zeros(len(v))
    for i in range(14):
        k = g.normal(size=3)*freq*(1+i/5); d += np.sin(v@k+g.uniform(0, 6.3))/(1+i/4)
    s.vertices = v*(r*(1+amp*d/3))[:, None]*np.array(sc); return s
def tube(pts, rad, n=14):
    p = pv.Spline(np.array(pts, float), 40); p['r'] = np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(rad)), rad)
    return p.tube(scalars='r', absolute=True, n_sides=n, capping=True)

# ---------------- waste items: list of (mesh, colour, kw) ; resting height = -zmin ----------------
def make_item(kind, seed):
    if kind == 'Banana peel':
        a = np.linspace(-1.1, 1.1, 9); c = np.c_[34*np.cos(a)-26, 34*np.sin(a), 0*a]
        return [(tube(c, [3, 8, 10.5, 11.5, 11.5, 11, 10, 7, 3]), '#f2c81e', {}), (tube(c[-2:]+[0, 0, 0], [5, 3.6]), '#6d4d1c', {}),
                (tube(c[:2], [3.4, 6]), '#6d4d1c', {})]
    if kind == 'Apple':
        pr = [[0, -17], [7, -20], [15, -15], [21, -2], [21, 8], [15, 17], [7, 18], [0, 13]]
        q = pv.Spline(np.c_[pr, np.zeros(len(pr))].astype(float), 40).points[:, :2]; q[:, 0] = np.clip(q[:, 0], 0, None); q[[0, -1], 0] = 0
        return [(lathe(q), '#c62f2b', dict(roughness=.3)), (cyl([1, 0, 19], 'z', 1.4, 14, 8), '#5a3b1c', {}),
                (lumpy(6, .05, 1, 2, (1.3, .6, .18)).apply_translation([8, 0, 22]), '#4d9a34', {})]
    if kind == 'Vegetable':
        return [(lumpy(22, .34, seed, 4, (1.1, 1.25, .75), 4), '#6fb53a', {}), (lumpy(12, .25, seed+1, 3, (1.2, 1.2, .8)).apply_translation([6, 4, 8]), '#b9dc80', {})]
    if kind == 'Plastic bottle':
        b = lathe([[0, -40], [14, -40], [16, -37], [16, -14], [14.6, -11], [16, -8], [16, 12], [14, 20], [6.5, 31], [6.5, 37], [0, 37]]); cap = cyl([0, 0, 39], 'z', 7.6, 8)
        lab = cyl([0, 0, 2], 'z', 16.5, 17)
        o = [(b, '#9fd4ec', dict(roughness=.12)), (cap, '#1c62c4', {}), (lab, '#f0f4f7', {})]
        for m, _, _ in o: m.apply_transform(R(np.pi/2, [1, 0, 0]))
        return o
    if kind == 'Metal can':
        b = lathe([[0, -29], [13, -29], [16.5, -25], [16.5, 24], [13.5, 29], [0, 27.5]]); lab = cyl([0, 0, 0], 'z', 16.8, 44)
        o = [(b, '#d5d8dc', dict(metallic=.85, roughness=.28)), (lab, '#c9352f', dict(metallic=.5, roughness=.35)), (cyl([0, 0, 0], 'z', 17, 9), '#f4f4f4', {})]
        for m, _, _ in o: m.apply_transform(R(np.pi/2, [1, 0, 0]))
        return o
    if kind == 'Paper':
        s = lumpy(20, .22, seed, 3, (1.1, 1, .9), 5); return [(s, '#f3efe4', dict(flat=True))]
INFO = {  # organic?, moisture %, metal, weight g
 'Banana peel': (1, 82, 0, 115), 'Apple': (1, 85, 0, 150), 'Vegetable': (1, 91, 0, 95),
 'Plastic bottle': (0, 4, 0, 28), 'Metal can': (0, 3, 1, 16), 'Paper': (0, 9, 0, 12)}
SEQ = ['Banana peel', 'Plastic bottle', 'Apple', 'Paper', 'Vegetable', 'Metal can', 'Banana peel', 'Metal can', 'Apple', 'Plastic bottle',
       'Vegetable', 'Metal can', 'Banana peel', 'Plastic bottle', 'Apple', 'Paper', 'Vegetable', 'Metal can', 'Banana peel', 'Plastic bottle',
       'Apple', 'Metal can', 'Vegetable', 'Paper', 'Banana peel']
T_DROP = [26+2.8*k + (2.8 if k >= 20 else 0) for k in range(len(SEQ))]
BAGS = [13.6, 49.0, 80.8]
T_FALL = np.sqrt(2*(548-TOP-18)/G); T_IR = T_DROP[0]+T_FALL*.8; T_BELT = T_IR+.6
def belt(t):   # belt travel with a soft start
    x = max(0, t-T_BELT); return SPEED*(x-.6+.6*np.exp(-x/.6))
_tt = np.linspace(0, 130, 13001); _bb = np.array([belt(t) for t in _tt])
def when(b): return np.interp(b, _bb, _tt)

class Item:
    def __init__(s, k):
        s.k, s.kind = k, SEQ[k]; s.org, s.moist, s.metal, s.w = INFO[s.kind]
        g = np.random.default_rng(100+k); s.parts = make_item(s.kind, k)
        pts = np.vstack([pv.wrap(m).points for m, _, _ in s.parts]); s.h = -pts[:, 2].min(); s.bb = np.array([pts.min(0), pts.max(0)])
        s.yaw = g.uniform(-.5, .5); s.y = g.uniform(-18, 18); s.spin = g.normal(size=3); s.spin /= np.linalg.norm(s.spin)
        s.rq = R(g.uniform(0, 6), g.normal(size=3)); s.t0 = T_DROP[k]; s.tl = s.t0+T_FALL; s.b0 = belt(s.tl)
        s.te = when(s.b0+832-X_DROP)                       # leaves belt
        s.tt = s.te+.42; s.ts = s.tt+.55; s.tf = s.ts+.55; s.tb = s.tf+.42   # on tray, starts slide, leaves tray, in bin
        s.batch = min(k//10, 2); i = k % 10; s.vis0 = BAGS[s.batch]+2.6+.28*(i % 10)
        s.hop = np.array([85+[-40, 0, 40, -20, 22][i % 5]*(1+.25*(i//5)), [-30, 25, -20, 38, 34][i % 5]*1.1, 606+40*(i//5)+g.uniform(0, 8)])
        n = sum(INFO[q][0] == s.org for q in SEQ[:k]); s.n = n; lay, j = divmod(n, 6)
        cx = 1002 if s.org else 778
        s.slot = np.array([cx+[-55, 0, 55][j % 3]+g.uniform(-6, 6), [-40, 40][j//3 if lay % 2 else 1-j//3]+g.uniform(-6, 6), 68+36*lay+g.uniform(0, 5)])
    def pose(s, t):
        """4x4 matrix or None when hidden"""
        yaw = R(s.yaw, [0, 0, 1])
        if t < s.vis0: return None
        if t < s.t0:
            q = ss(s.t0-1.0, s.t0, t); g = ss(0, 1.6, t-s.vis0); p = (np.array([85, 0, 625])*(1-g)+s.hop*g)*(1-q)+np.array([85, s.y*.5, 548])*q   # emerges from the torn bag
            j = 1.6*np.array([np.sin(19*t+s.k), np.sin(23*t+2*s.k), np.sin(17*t+3*s.k)])
            return T(p+j)@R(.12*np.sin(8*t+s.k)+(1-q)*s.k, s.spin)@yaw@np.diag([*[(.15+.85*g)*(1-.35*q)]*3, 1])
        if t < s.tl:
            u = t-s.t0; v = u/T_FALL; c = .65+.35*ss(.55, 1, v); return T([85+(X_DROP-85)*ss(.45, 1, v), s.y*(.5+.5*v), 548-G*u*u/2+(s.h-18)*v])@yaw@np.diag([c, c, c, 1])
        if t < s.te:
            b = 5*abs(np.sin(9*(t-s.tl)))*np.exp(-6*(t-s.tl)); return T([X_DROP+belt(t)-s.b0, s.y, TOP+s.h+b])@yaw
        if t < s.tt:
            u = (t-s.te)/.42; z0 = TOP+s.h; z1 = PZ+12+s.h
            return T([832+50*u, s.y, z0-(z0-z1)*u*u])@R(.5*np.sin(np.pi*u), [0, 1, 0])@yaw
        a = np.radians(tray_angle(t)); P = T([PX, 0, PZ])@R(a, [0, 1, 0]); sg = 1 if s.org else -1
        x = -8+sg*(100+sg*8)*max(0, min(1, (t-s.ts)/.55))**2 if t > s.ts else -8
        if t < s.tf: return P@T([x, s.y, 12+s.h])@yaw
        Pf = T([PX, 0, PZ])@R(np.radians(sg*TILT), [0, 1, 0])@T([sg*100-0*8, s.y, 12+s.h])@yaw
        if t < s.tb:
            u = (t-s.tf)/.42; p0 = Pf[:3, 3]; p = p0+(s.slot-p0)*np.array([u, u, .35*u+.65*u*u])
            M = T(p)@R(1.8*u*(1-u)*2, s.spin); Q = Pf.copy(); Q[:3, 3] = 0
            return M@(Q if u < .5 else s.rq)
        return T(s.slot)@s.rq
ITEMS = None
def items():
    global ITEMS
    if ITEMS is None: ITEMS = [Item(k) for k in range(len(SEQ))]
    return ITEMS
def tray_angle(t):
    for i in items():
        if i.tt-.1 < t < i.tb+.9:
            return (1 if i.org else -1)*TILT*(ss(i.tt+.1, i.ts, t)-ss(i.tb+.05, i.tb+.6, t))
    return 0.
def weights(t):      # (other, organic) grams with a short settling time
    w = [0., 0.]
    for i in items():
        if t > i.tb: w[i.org] += i.w*(1-np.exp(-(t-i.tb)*5)*np.cos(14*(t-i.tb)))
    return w
def counts(t): return [sum(1 for i in items() if t > i.tb and i.org == o) for o in (0, 1)]
def fills(t): return [min(99, sum(4.5*ss(i.tb, i.tb+.5, t) for i in items() if i.org == o)) for o in (0, 1)]
def beam_broken(t): return any(i.t0+T_FALL*.8 < t < i.tl+.65 for i in items())
def blade_angle(t):  # spins from just before the bag lands
    x = max(0, t-13.2); return 2.6*(x-1+np.exp(-x))

# ---------------- scene ----------------
def blade():
    n = 5; a = []
    for i in range(n):
        for da, r in ((0, 14), (.55, 15), (1.0, 23.5), (1.12, 23.5)):
            q = 2*np.pi*i/n+da; a.append([r*np.cos(q), r*np.sin(q)])
    m = m3.Manifold.extrude(m3.CrossSection([a]), 7).to_mesh()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)
NOSH = {'base', 'belt', 'beam', 'ir_led', 'ebox_cut', 'hopper_cut', 'pulse', 'panel', 'pi', 'esp', 'drv', 'lens', 'wire1', 'wire2', 'wire3'}
class Scene:
    def __init__(s, size=(1920, 1080)):
        s.pl = pl = pv.Plotter(off_screen=True, window_size=size, lighting='none'); s.size = size
        s.act = {}; s.sh = {}; P = lambda n: trimesh.load(f'{ROOT}/parts/{n}.stl')
        white = dict(roughness=.45); al = dict(metallic=.6, roughness=.35)
        s.add('base', P('base'), '#d4d8dc'); s.add('legs', P('legs'), '#d9b98c', roughness=.7)
        s.add('belt', P('belt'), '#26282c', roughness=.75); s.add('rollers', P('rollers'), '#9aa0a8', **al)
        s.add('rails', P('side_rails'), '#eceff2', **white); s.add('bearings', P('bearings'), '#8d949d', **al)
        eb = P('electronics_box'); s.add('ebox', eb, '#c9ced4', **white)
        cut = D([eb, box(0, 340.9, -100, -60, 34, 226)]); s.add('ebox_cut', cut, '#c9ced4', **white)
        h = P('hopper'); s.add('hopper', h, '#e8ebee', **white)
        s.add('hopper_cut', D([h, box(-100, 300, -200, -34, 480, 700)]), '#e8ebee', **white)
        s.add('brackets', P('hopper_brackets'), '#ced3d9', **white)
        s.add('supports', P('tray_supports'), '#b9c0c8', **al); s.add('servo', P('servo'), '#24262b')
        s.add('tray', P('tray'), '#f4f5f6', **white)
        s.add('mast', P('camera_mast'), '#dfe3e7', **white); s.add('camera', P('camera'), '#1b1c20', roughness=.3)
        f = np.array([-np.cos(PITCH), 0, -np.sin(PITCH)])
        gl = trimesh.creation.cylinder(radius=9, height=1.5); gl.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], f)); gl.apply_translation(CAM+f*.6)
        s.add('lens', gl, '#274b7a', roughness=.08, metallic=.6)
        for n, x0, c in (('bin_blue', 679, '#1b66d6'), ('bin_green', 903, '#1f9e50')):
            s.add(n, D([box(x0, x0+198, -92, 92, 48, 210), box(x0+4, x0+194, -88, 88, 52, 211)]), c, roughness=.4)
            # load cell: bar + plates, and a level sensor at the rim
            s.add(n+'_lc', cat([box(x0+30, x0+168, y, y+20, 33, 45) for y in (-84, 64)]), '#e0a83a', **al)
            s.add(n+'_lc2', cat([box(x0+20, x0+60, -88, 88, 30, 33), box(x0+138, x0+178, -88, 88, 45, 48)]), '#767e88', **al)
            s.add(n+'_ir', cat([box(x0+84, x0+114, -100, -80, 196, 222)]), '#15171b')
            s.add(n+'_ired', cat([cyl([x0+92, -100.5, 209], 'y', 4, 3), ]), '#ff3b30', glow=True)
            s.add(n+'_ired2', cat([cyl([x0+106, -100.5, 209], 'y', 4, 3), ]), '#30343c')
        # shredder
        for n, x, off in (('bladeL', 62, 0), ('bladeR', 108, 1)):
            b = [cyl([0, 0, 0], 'y', 8, 116)]
            for i in range(6):
                q = blade(); q.apply_transform(R(np.pi/2, [1, 0, 0])); q.apply_transform(R(i*.42, [0, 1, 0])); q.apply_translation([0, -38+16*i+8*off-(.0), 0]); b.append(q)
            s.add(n, cat(b), '#aeb6c0', metallic=.8, roughness=.3)
        s.add('shred_motor', cat([box(44, 126, 78, 92, 538, 584), cyl([85, 114, 561], 'y', 19, 46)]), '#33373e')
        s.add('shred_cap', cyl([85, 139, 561], 'y', 13, 5), '#b98b2d', **al)
        # conveyor gear motor at tail roller
        s.add('motor', cat([box(-22, 22, -136, -112, 378, 422), cyl([0, -163, 400], 'y', 19, 54)]), '#3b4048', roughness=.4)
        s.add('motor_cap', cyl([0, -191, 400], 'y', 16, 4), '#c79a35', **al)
        s.add('motor_mark', box(-3, 3, -194.5, -193, -14, 14), '#ffffff')
        # IR break-beam at the drop zone
        s.add('ir', cat([box(IR_X-9, IR_X+9, y0, y1, 440, 474) for y0, y1 in ((-96, -80), (80, 96))]), '#15171b')
        s.add('ir_led', cat([cyl([IR_X, -79, 462], 'y', 4, 3), cyl([IR_X, 79, 462], 'y', 4, 3)]), '#ff3b30', glow=True)
        s.add('beam', cyl([IR_X, 0, 462], 'y', .9, 158, 10), '#ff3b30', glow=True)
        # moisture probes and inductive sensor on slim brackets at the rear rail
        s.add('sens_br', cat([box(MOIST_X-8, MOIST_X+8, 95, 103, 400, 520), box(MOIST_X-8, MOIST_X+8, -32, 103, 512, 520),
                              box(IND_X-14, IND_X+14, 95, 103, 400, 480)]), '#8d949d', **al)
        s.add('moist_head', cat([box(MOIST_X-9, MOIST_X+9, y-11, y+11, 494, 512) for y in (-20, 20)]), '#15171b')
        s.add('moist_probe', cat([box(MOIST_X-1, MOIST_X+1, y-9+d, y-3+d, 479, 494) for y in (-20, 20) for d in (0, 12)]), '#d8a531', **al)
        s.add('ind_body', cyl([IND_X, 92, 457], 'y', 10, 60), '#c6ccd4', **al); s.add('ind_nut', cat([cyl([IND_X, 92, 457], 'y', 15, 6, 6), cyl([IND_X, 106, 457], 'y', 15, 6, 6)]), '#a88a3a', **al)
        s.add('ind_tip', cyl([IND_X, 58, 457], 'y', 10, 9), '#f07a1a')
        # controller boards
        by = 38
        s.add('panel', box(72, 338, by+3, by+7, 40, 220), '#39414c')
        s.add('pi', box(88, 190, by-1, by+1, 108, 176), '#12804a'); s.add('pi_chip', cat([box(122, 144, by-5, by-1, 132, 154), box(150, 164, by-4, by-1, 136, 152)]), '#b9c0c8', **al)
        s.add('pi_ports', cat([box(172, 194, by-18, by-1, z, z+17) for z in (111, 133, 155)]), '#cfd5db', **al)
        s.add('pi_gpio', box(96, 160, by-8, by-1, 167, 173), '#15171b')
        s.add('esp', box(232, 304, by-1, by+1, 122, 158), '#16181d'); s.add('esp_mod', box(262, 298, by-5, by-1, 127, 153), '#c6ccd4', **al)
        s.add('esp_pins', cat([box(234, 302, by-7, by-1, 123, 125.5), box(234, 302, by-7, by-1, 154.5, 157)]), '#c9a13b')
        s.add('drv', box(240, 296, by-1, by+1, 60, 100), '#b3262b'); s.add('drv_hs', box(256, 280, by-20, by-1, 66, 94), '#22252a')
        w = [[(150, by-8, 172), (170, by-14, 196), (220, by-14, 200), (250, by-10, 180), (256, by-6, 156)]]
        s.wire = pv.Spline(np.array(w[0], float), 60)
        s.add('wire1', s.wire.tube(radius=2), '#2f8fe0'); s.add('wire2', pv.Spline(np.array([(280, by-6, 124), (284, by-18, 112), (270, by-8, 98)], float), 30).tube(radius=2), '#e0a020')
        s.add('wire3', pv.Spline(np.array([(268, by-14, 66), (262, by-12, 52), (200, by-10, 48), (80, by-10, 50)], float), 30).tube(radius=2), '#d8443c')
        s.add('pulse', pv.Sphere(radius=4.5), '#7fe3ff', glow=True); s.add('led_pi', box(94, 98, by-4, by-1, 112, 116), '#37e36b', glow=True); s.add('led_esp', box(236, 240, by-4, by-1, 146, 150), '#3b8bff', glow=True)
        # belt seams, moved every frame
        s.nst = 24; s.stripe = pv.PolyData(np.zeros((s.nst*4, 3)), np.hstack([[4, 4*i, 4*i+1, 4*i+2, 4*i+3] for i in range(s.nst)])); s.stripes(0)
        s.act['stripes'] = pl.add_mesh(s.stripe, color='#5b616b', lighting=True, ambient=.5, diffuse=.5)
        # garbage bag + scraps
        bag = lumpy(58, .13, 7, 5, (1, 1, 1.0), 4); v = bag.vertices; k = np.clip((v[:, 2]-30)/40, 0, 1); bag.vertices = np.c_[v[:, :2]*(1-.85*k**1.0)[:, None], v[:, 2]+k*26]
        neck = lumpy(13, .3, 9, 4, (1.2, 1.2, .9), 5); neck.apply_translation([0, 0, 88]); tie = cyl([0, 0, 79], 'z', 9, 4)
        s.add('bag', cat([bag, neck]), '#17191d', roughness=.28); s.add('bagtie', tie, '#e23b33')
        s.scr = []
        g = np.random.default_rng(5)
        for i in range(26):
            q = lumpy(9, .5, 50+i, 2, (1, .9, .12), 3); n = f'scr{i}'; s.add(n, q, '#1d2025', roughness=.3); s.scr.append((n, g.uniform(0, 9.0), g.uniform(-55, 55), g.uniform(-45, 45), g.uniform(60, 120), g.normal(size=3)))
        s.itact = []
        for it in items():
            a = []
            for j, (m, c, kw) in enumerate(it.parts): a.append(s.add(f'it{it.k}_{j}', m, c, **kw))
            s.itact.append(a)
        # round stage
        st = pv.Disc(center=(540, 0, -1), inner=0, outer=1250, r_res=30, c_res=160).triangulate()
        pl.add_mesh(st, color='#c3ccd6', pbr=True, roughness=.85, metallic=0)
        ln = []
        for q in range(-1200, 1201, 150):
            h = np.sqrt(1250**2-q*q); ln += [pv.Line((540+q, -h, .4), (540+q, h, .4)), pv.Line((540-h, q, .4), (540+h, q, .4))]
        pl.add_mesh(pv.MultiBlock(ln).combine(), color='#aab6c3', line_width=1, ambient=1, diffuse=0)
        s.lights()
    def add(s, n, m, c, glow=False, flat=False, metallic=0., roughness=.5):
        m = pv.wrap(m).extract_surface(algorithm='dataset_surface').triangulate().clean()
        if glow: a = s.pl.add_mesh(m, color=c, ambient=1, diffuse=0)
        elif flat: a = s.pl.add_mesh(m, color=c, pbr=True, metallic=metallic, roughness=.9)
        else: a = s.pl.add_mesh(m, color=c, pbr=True, metallic=metallic, roughness=roughness, smooth_shading=True, split_sharp_edges=True, feature_angle=35)
        s.act[n] = a
        if n not in NOSH:
            h = s.pl.add_mesh(m, color='#b2b7bd', ambient=1, diffuse=0); h.user_matrix = SHP; s.sh[id(a)] = h
        return a
    def lights(s):
        pl = s.pl; pl.set_background('#b9c6d4', top='#eef3f8')
        W, H = 256, 128; v = np.linspace(0, 1, H)[:, None]*np.ones((1, W)); im = 74+50*(1-v)     # soft studio environment
        u = np.linspace(0, 1, W)[None]*np.ones((H, 1))
        for uc in (.15, .55, .85): im += 130*np.exp(-((u-uc)/.06)**2-((v-.28)/.12)**2)
        im[int(H*.55):] *= .72
        tex = pv.Texture(np.repeat(np.clip(im, 0, 255).astype(np.uint8)[..., None], 3, 2)); tex.mipmap = True; tex.interpolate = True
        s.tex = tex; pl.renderer.SetEnvironmentTexture(tex.to_skybox().GetTexture(0) if 0 else tex, False); pl.renderer.UseImageBasedLightingOn(); pl.renderer.SetEnvironmentUp(0, 0, 1); pl.renderer.SetEnvironmentRight(1, 0, 0)
        pl.add_light(pv.Light(position=KEY, focal_point=(0, 0, 0), intensity=2.0, color='#fff6ea'))
        pl.add_light(pv.Light(position=(2600, -900, 1400), focal_point=(540, 0, 300), intensity=.4, color='#e4efff'))
    def passes(s):
        s.pl.enable_ssao(radius=70, bias=2, kernel_size=64, blur=True); s.pl.enable_anti_aliasing('ssaa')
    def stripes(s, b):
        P = 2*L+2*np.pi*RB; u = (np.arange(s.nst)*P/s.nst+b) % P; pts = []
        for e in (-1.6, 1.6):
            for y in (-74.5, 74.5):
                q = (u+e) % P; x = np.empty_like(q); z = np.empty_like(q); r = RB+.35; h = np.pi*RB
                A = q < L; x[A] = q[A]; z[A] = ZB+r
                B = (q >= L) & (q < L+h); a = (q[B]-L)/RB; x[B] = L+r*np.sin(a); z[B] = ZB+r*np.cos(a)
                C = (q >= L+h) & (q < 2*L+h); x[C] = L-(q[C]-L-h); z[C] = ZB-r
                E = q >= 2*L+h; a = (q[E]-2*L-h)/RB; x[E] = -r*np.sin(a); z[E] = ZB-r*np.cos(a)
                pts.append(np.c_[x, np.full_like(x, y), z])
        s.stripe.points = np.stack([pts[0], pts[1], pts[3], pts[2]], 1).reshape(-1, 3)
    def setm(s, a, M):
        a.user_matrix = M
        if id(a) in s.sh: s.sh[id(a)].user_matrix = SHP@M
    def setv(s, a, v):
        a.SetVisibility(bool(v))
        if id(a) in s.sh: s.sh[id(a)].SetVisibility(bool(v))
    def mat(s, n, M): s.setm(s.act[n], M)
    def vis(s, n, v): s.setv(s.act[n], v)
    def update(s, t, cut_hopper=False, open_box=False):
        s.vis('hopper', not cut_hopper); s.sh[id(s.act['hopper'])].SetVisibility(True); s.sh[id(s.act['ebox'])].SetVisibility(True); s.vis('hopper_cut', cut_hopper); s.vis('ebox', not open_box); s.vis('ebox_cut', open_box)
        a = blade_angle(t); s.mat('bladeL', T([62, 0, 561])@R(a, [0, 1, 0])); s.mat('bladeR', T([108, 0, 561])@R(-a, [0, 1, 0]))
        b = belt(t); s.stripes(b); s.mat('motor_mark', T([0, 0, 400])@R(b/RB, [0, 1, 0]))
        s.mat('tray', T([PX, 0, PZ])@R(np.radians(tray_angle(t)), [0, 1, 0])@T([-PX, 0, -PZ]))
        s.vis('beam', not beam_broken(t) and t > 25-12)
        for i, it in enumerate(items()):
            M = it.pose(t)
            for q in s.itact[i]:
                s.setv(q, M is not None)
                if M is not None: s.setm(q, M)
        # bag
        tb = max([q for q in BAGS if t >= q], default=None); show = tb is not None and t-tb < 8
        s.vis('bag', show); s.vis('bagtie', show and t-tb < 4)
        if show:
            u = t-tb; f = 1.05; z = 1260-min(u/f, 1)**2*(1260-672) if u < f else 672-60*ss(f, 8, u)
            q = 1-.8*ss(1.6, 7.6, u); jig = (u > f)*2.2*np.array([np.sin(21*t), np.sin(17*t), np.sin(25*t)]); sq = 1-.12*np.exp(-6*max(0, u-f))*(u > f)
            M = T(np.array([85, 0, z])+jig)@R(.25*np.sin(3*t)*(u > f)*.4+.25*(1-min(u, f)), [0, 1, 0])@np.diag([.6+.4*q, .6+.4*q, q*sq, 1]); s.mat('bag', M); s.mat('bagtie', M)
        for n, t1, vx, y, vz, ax in s.scr:
            v = False
            for q in BAGS:
                u = (t-q-1.6-t1)
                if 0 <= u < 1.5 and t1 < 8.5:
                    v = True; z = 590+vz*2.2*u-190*u*u; s.mat(n, T([85+vx*u*.75, y, max(z, 574)])@R(7*u+t1, ax)@np.diag([1, 1, 1, 1])*1.0)
            s.vis(n, v)
        s.vis('pulse', open_box)
        if open_box: s.mat('pulse', T(s.wire.points[int((t*1.1 % 1)*59)]))
        s.vis('led_pi', int(t*6) % 3 > 0); s.vis('led_esp', int(t*4) % 2)
    def look(s, pos, foc, ang=30, up=(0, 0, 1)):
        c = s.pl.camera; c.position, c.focal_point, c.up, c.view_angle = pos, foc, up, ang
        d = np.linalg.norm(np.array(pos)-np.array(foc)); s.pl.renderer.ResetCameraClippingRange(); n, f = c.clipping_range; c.clipping_range = (max(n, 12), min(f, 9000))
    def shoot(s):     # render + simple grade (contrast curve, saturation)
        s.pl.render(); im = s.pl.screenshot(None, return_img=True)[..., :3].astype(np.float32)/255
        g = im.mean(2, keepdims=True); im = np.clip(g+(im-g)*1.35, 0, 1); im = im*(1-.45)+.45*im*im*(3-2*im)
        return (im*255).astype(np.uint8)
    def feed(s):
        f = np.array([-np.cos(PITCH), 0, -np.sin(PITCH)]); s.look(CAM+f*3, CAM+500*f, VFOV, (-np.sin(PITCH), 0, np.cos(PITCH))); s.vis('lens', 0); s.vis('camera', 0)
        im = s.shoot(); s.vis('lens', 1); s.vis('camera', 1); return im
    def project(s, pts):
        """screen pixels of 3D points with the current camera"""
        c = s.pl.camera; p = np.atleast_2d(np.array(pts, float)); e = np.array(c.position); f = np.array(c.focal_point)-e; f /= np.linalg.norm(f)
        r = np.cross(f, c.up); r /= np.linalg.norm(r); u = np.cross(r, f); v = p-e; d = v@f; k = s.size[1]/2/np.tan(np.radians(c.view_angle/2))
        return np.c_[s.size[0]/2+k*(v@r)/d, s.size[1]/2-k*(v@u)/d]
