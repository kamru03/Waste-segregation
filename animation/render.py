"""python render.py out.mp4 | python render.py still 5 18 ... (writes PNGs next to --dir)"""
import sys, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import twin as tw
from twin import ss, items
W, H, FPS = 1920, 1080, 30
F = {}
def font(sz, b=0):
    k = (sz, b)
    if k not in F: F[k] = ImageFont.truetype('C:/Windows/Fonts/'+['segoeui.ttf', 'seguisb.ttf', 'segoeuib.ttf'][b], sz)
    return F[k]
NAVY, CY, WT, MU, GR, BL, RD = (13, 24, 40), (70, 200, 240), (255, 255, 255), (166, 184, 204), (64, 200, 118), (84, 156, 255), (255, 92, 80)

# ---- shots: start, end, camera keys [(pos, focus, angle), ...] ----
def orb(az, el, r, foc=(540, 0, 400), ang=30):
    a, e = np.radians(az), np.radians(el); return (np.array(foc)+r*np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)]), foc, ang)
SH = [
 ('intro',   0,    6.0,  [orb(-128, 14, 2350, (540, 0, 420)), orb(-62, 20, 2250, (540, 0, 420))]),
 ('intro2',  6.0,  9.2,  [((-420, -700, 1080), (170, 0, 560), 34), ((-120, -860, 980), (200, 0, 520), 34)]),
 ('intro3',  9.2,  12.4, [((1750, -700, 900), (880, 0, 330), 34), ((1600, -980, 720), (860, 0, 300), 34)]),
 ('drop',    12.4, 16.2, [((560, -1150, 1080), (120, 0, 760), 34), ((430, -900, 960), (95, 0, 680), 32)]),
 ('shred',   16.2, 25.2, [((330, -600, 830), (88, 0, 600), 28), ((150, -560, 800), (88, 0, 585), 25)]),
 ('ir',      25.2, 29.4, [((390, -330, 600), (112, 0, 470), 32), ((360, -340, 590), (125, 0, 455), 32)]),
 ('motor',   29.4, 36.0, [((-330, -640, 560), (40, -60, 420), 32), ((60, -760, 720), (300, 0, 430), 34)]),
 ('camera',  36.0, 42.6, [((1330, -330, 1060), (800, 0, 640), 40), ((1240, -420, 1090), (690, 0, 560), 40)]),
 ('pi',      42.6, 47.0, [((120, -500, 250), (185, 0, 140), 30), ((190, -430, 210), (190, 0, 138), 30)]),
 ('sensors', 47.0, 52.4, [((330, -330, 640), (510, 10, 455), 32), ((430, -350, 620), (545, 10, 455), 30)]),
 ('esp',     52.4, 55.6, [((330, -420, 220), (230, 0, 130), 28), ((290, -380, 200), (245, 0, 130), 28)]),
 ('divert',  55.6, 66.0, [((1480, -840, 690), (860, 0, 275), 31), ((1570, -690, 750), (865, 0, 265), 31)]),
 ('bins',    66.0, 72.6, [((1230, -520, 700), (900, 0, 190), 33), ((1120, -600, 690), (890, 0, 180), 33)]),
 ('cells',   72.6, 80.0, [((1060, -700, 150), (750, 0, 170), 33), ((1000, -740, 130), (760, 0, 170), 33)]),
 ('full',    80.0, 87.5, [orb(-112, 22, 2000, (480, 0, 500), 32), orb(-72, 22, 2000, (530, 0, 480), 32)]),
 ('end',     87.5, 100., [orb(-70, 20, 1500, (560, 0, 430), 32), orb(-50, 17, 2900, (540, 0, 420), 32)])]
TITLES = {'intro': ('Automated Waste Segregation System', 'Digital twin overview'), 'drop': ('1  Waste loading', 'Garbage bag enters the hopper'),
 'shred': ('2  Bag opening', 'Two blades rotate in opposite directions'), 'ir': ('3  Waste detection', 'IR sensor triggers the conveyor motor'),
 'motor': ('3  Conveyor start', 'Waste moves towards the inspection area'), 'camera': ('4  Image capture', 'The camera sees the full belt'),
 'pi': ('4  AI classification', 'Raspberry Pi identifies each item'), 'sensors': ('4  Sensor inspection', 'Moisture and metal checks'),
 'esp': ('5  Control', 'ESP32 receives the result and drives the servo'), 'divert': ('5  Sorting', 'The tilting diverter directs each item'),
 'bins': ('6  Bin level monitoring', 'IR sensors check how full each bin is'), 'cells': ('6  Weight monitoring', 'Load cells under each bin feed the dashboard'),
 'full': ('7  Integrated operation', 'All stages working together')}
GROUP = [('intro', 0, 12.4)]
def cam(sh, t):
    q = np.clip((t-sh[1])/(sh[2]-sh[1]), 0, 1); q = .75*q+.25*q*q*(3-2*q) if sh[0] != 'end' else q*q*(3-2*q)
    a, b = sh[3]; return [np.array(a[i], float)*(1-q)+np.array(b[i], float)*q for i in range(3)]
def view(sc, sh, t):
    n = sh[0]; sc.update(t, cut_hopper=n in ('shred',), open_box=n in ('pi', 'esp')); p, f, a = cam(sh, t); sc.look(p, f, float(a))

class Ov:
    def __init__(s, im): s.im = Image.fromarray(im).convert('RGB'); s.d = ImageDraw.Draw(s.im, 'RGBA')
    def card(s, x, y, w, h, a=1, acc=None):
        s.d.rounded_rectangle([x, y, x+w, y+h], 14, fill=NAVY+(int(222*a),))
        if acc: s.d.rounded_rectangle([x, y+16, x+5, y+h-16], 2, fill=acc+(int(255*a),))
    def text(s, x, y, t, sz=26, c=WT, b=0, a=1, an='la'): s.d.text((x, y), t, font=font(sz, b), fill=c+(int(255*a),), anchor=an)
    def w(s, t, sz, b=0): return s.d.textlength(t, font=font(sz, b))
    def label(s, p, txt, dx, dy, a=1, c=CY):
        if a <= .01: return
        x, y = p; w = s.w(txt, 25, 1)+32; X, Y = np.clip(x+dx, w/2+20, W-w/2-20), np.clip(y+dy, 40, H-75)
        s.d.line([x, y, X, Y], fill=NAVY+(int(230*a),), width=3); s.d.ellipse([x-7, y-7, x+7, y+7], fill=c+(int(255*a),), outline=NAVY+(int(255*a),), width=2)
        x0 = X-w/2; s.d.rounded_rectangle([x0, Y-23, x0+w, Y+23], 10, fill=NAVY+(int(232*a),)); s.text(X, Y-1, txt, 25, WT, 1, a, 'mm')
    def bar(s, x, y, w, h, v, c, a=1):
        s.d.rounded_rectangle([x, y, x+w, y+h], h//2, fill=(255, 255, 255, int(45*a)))
        if v > .01: s.d.rounded_rectangle([x, y, x+max(h, w*v), y+h], h//2, fill=c+(int(255*a),))

def inspected(t, x):   # item currently nearest to belt position x, and its position
    b = [(abs(tw.X_DROP+tw.belt(t)-i.b0-x), i) for i in items() if i.tl < t < i.te]
    return min(b, key=lambda q: q[0], default=(999, None))
def conf(i): return 94+(i.k*37 % 50)/10
def cls(i): return ('ORGANIC', GR) if i.org else ('OTHER', BL)

def overlay(sc, sh, t, im, feed=None, boxes=None):
    o = Ov(im); n, t0, t1 = sh[:3]; u = t-t0; a = float(ss(.15, .7, u)*(1-ss(t1-.35, t1-.05, t))); P = lambda *p: sc.project([p])[0]
    L = lambda p, txt, dx, dy, d=0, c=CY: o.label(P(*p), txt, dx, dy, a*float(ss(d, d+.5, u)), c)
    if n in TITLES:
        hd, sub = TITLES[n]; w = max(o.w(hd, 40, 1), o.w(sub, 27))+64; o.card(60, H-176, w, 116, a, CY)
        o.text(92, H-164, hd, 40, WT, 1, a); o.text(92, H-108, sub, 27, MU, 0, a)
    ww = o.w('Digital twin simulation, illustrative data', 20); o.d.rounded_rectangle([W-ww-64, H-46, W-36, H-12], 8, fill=NAVY+(130,)); o.text(W-50, H-42, 'Digital twin simulation, illustrative data', 20, (245, 248, 252), 0, 1, 'ra')
    if n == 'intro':
        L((85, 0, 675), 'Hopper with twin blades', -60, -90, 1.2); L((400, -80, 440), 'Conveyor', 40, -150, 1.7); L((950, 0, 900), 'Camera', -150, -30, 2.2)
        L((205, -90, 150), 'Control unit', -260, 60, 2.7); L((890, -60, 300), 'Tilting diverter', 330, -60, 3.2); L((1000, -92, 120), 'Two waste bins', 260, 70, 3.7)
    if n == 'intro2': L((85, 110, 675), 'Feed hopper', 190, -80, .4); L((tw.IR_X, -90, 470), 'IR sensor', 300, 90, 1.0)
    if n == 'intro3': L((890, 0, 300), 'Tilting diverter', -330, 110, .4); L((1000, -92, 130), 'Organic waste', 250, 60, .7, GR); L((778, -92, 130), 'Other waste', -330, 110, 1.0, BL)
    if n == 'shred': L((40, -40, 565), 'Blade 1', -270, 60, 1); L((131, -40, 565), 'Blade 2', 290, 60, 1.2)
    if n == 'ir':
        br = tw.beam_broken(t); on = t > tw.T_BELT; L((tw.IR_X, -82, 466), 'IR sensor', -330, -40, .2, RD)
        o.card(W-560, H-236, 500, 176, a); 
        o.text(W-530, H-216, 'IR beam', 27, MU, 0, a); o.text(W-90, H-216, 'WASTE DETECTED' if br else 'Clear', 27, RD if br else GR, 1, a, 'ra')
        o.text(W-530, H-172, 'Conveyor motor', 27, MU, 0, a); o.text(W-90, H-172, 'RUNNING' if on else 'Stopped', 27, GR if on else MU, 1, a, 'ra')
        o.text(W-530, H-128, 'Belt speed', 27, MU, 0, a); o.text(W-90, H-128, f'{(tw.belt(t+.01)-tw.belt(t))/.01:.0f} mm/s', 27, WT, 1, a, 'ra')
    if n == 'motor': L((0, -165, 418), 'Conveyor motor', -60, -190, .4)
    if n == 'camera':
        L((970, 0, 915), 'Camera', -170, -60, .3)
        if feed is not None:
            cw = int(H*np.tan(np.radians(24.5))/np.tan(np.radians(31))); sc_ = 830/H; fw = int(cw*sc_); q = feed.crop(((W-cw)//2, 0, (W+cw)//2, H)).resize((fw, 830), Image.LANCZOS)
            x0, y0 = 60, 38; m = Image.new('L', q.size, int(255*a)); o.card(x0-8, y0-8, fw+16, 846, a); o.im.paste(q, (x0, y0), m)
            for (bx, i, px) in boxes:
                B = [x0+(bx[0]-(W-cw)/2)*sc_, y0+bx[1]*sc_, x0+(bx[2]-(W-cw)/2)*sc_, y0+bx[3]*sc_]
                if B[3] > y0+825 or B[1] < y0: continue
                nm, c = cls(i); s1 = px > 200; c = c if s1 else (235, 200, 70); o.d.rounded_rectangle(B, 5, outline=c+(int(255*a),), width=3)
                tx = f'{i.kind}  {conf(i):.0f}%' if s1 else 'Scanning'; ww = o.w(tx, 19, 1)+14; lx = min(B[2]+6, x0+fw-ww-4)
                o.d.rounded_rectangle([lx, B[1], lx+ww, B[1]+28], 5, fill=c+(int(255*a),)); o.text(lx+7, B[1]+13, tx, 19, NAVY, 1, a, 'lm')
            o.d.rounded_rectangle([x0+14, y0+14, x0+170, y0+50], 8, fill=NAVY+(int(220*a),)); o.d.ellipse([x0+24, y0+26, x0+36, y0+38], fill=RD+(int(255*a*(.4+.6*(int(t*2) % 2))),)); o.text(x0+46, y0+31, 'Live view', 22, WT, 1, a, 'lm')
    if n in ('pi', 'esp'):
        L((133, 33, 143), 'Raspberry Pi', -210 if n == 'pi' else -240, 190, .3); L((280, 33, 140), 'ESP32', 250, 130 if n == 'pi' else 60, .6)
        if n == 'esp': L((268, 18, 80), 'Motor driver', 330, 90, .9)
    if n == 'pi':
        k = min(int(u/1.4), 2); i = [x for x in items()][[4, 5, 6][k]]; nm, c = cls(i); x, y = W-610, 70; o.card(x, y, 550, 330, a, c); v = float(ss(.1, .8, u-k*1.4))
        o.text(x+32, y+22, 'AI classification', 26, MU, 0, a); o.text(x+32, y+60, i.kind, 44, WT, 1, a)
        for j, (lb, pr, cc) in enumerate((('Organic', conf(i) if i.org else 100-conf(i), GR), ('Other', 100-conf(i) if i.org else conf(i), BL))):
            yy = y+140+j*58; o.text(x+32, yy, lb, 26, WT, 0, a); o.bar(x+150, yy+12, 270, 14, pr/100*v, cc, a); o.text(x+520, yy, f'{pr*v:.0f}%', 26, WT, 1, a, 'ra')
        o.text(x+32, y+264, 'Result', 26, MU, 0, a); o.text(x+520, y+260, nm+' WASTE' if v > .95 else 'Processing', 30, c if v > .95 else MU, 1, a, 'ra')
    if n == 'sensors':
        L((tw.MOIST_X, -20, 512), 'Moisture sensors', -330, -120, .2); L((tw.IND_X, 70, 466), 'Inductive sensor', 230, -190, .5, (240, 140, 50))
        dm, im_ = inspected(t-.15, tw.MOIST_X); di, ii = inspected(t-.15, tw.IND_X); x, y = W-600, H-290; o.card(x, y, 540, 230, a)
        val = im_.moist if im_ and dm < 34 else 0; met = ii is not None and ii.metal and di < 30
        o.text(x+30, y+24, 'Moisture', 27, MU, 0, a); o.text(x+510, y+24, f'{val}%' if val else 'Waiting', 27, (CY if val > 40 else WT) if val else MU, 1, a, 'ra'); o.bar(x+30, y+70, 480, 14, val/100, CY, a)
        o.text(x+30, y+104, 'Reading', 27, MU, 0, a); o.text(x+510, y+104, ('Wet item' if val > 40 else 'Dry item') if val else 'No item', 27, WT, 1, a, 'ra')
        o.text(x+30, y+164, 'Metal', 27, MU, 0, a); o.text(x+510, y+164, 'METAL DETECTED' if met else 'None', 27, (255, 160, 70) if met else MU, 1, a, 'ra')
    if n == 'divert':
        i = next((i for i in items() if i.te-1.3 < t < i.tb+.75), None); x, y = 60, 60; ang = tw.tray_angle(t)
        L((890, 140, 285), 'Servo', 270, -170, .4)
        if i:
            nm, c = cls(i); o.card(x, y, 520, 226, a, c); o.text(x+32, y+20, 'Item', 25, MU, 0, a); o.text(x+488, y+18, i.kind, 30, WT, 1, a, 'ra')
            o.text(x+32, y+70, 'Class', 25, MU, 0, a); o.text(x+488, y+68, nm+' WASTE', 30, c, 1, a, 'ra'); o.text(x+32, y+120, 'Servo angle', 25, MU, 0, a); o.text(x+488, y+118, f'{abs(ang):.0f}°', 30, WT, 1, a, 'ra')
            o.text(x+32, y+170, 'Sent to', 25, MU, 0, a); o.text(x+488, y+168, 'Green bin' if i.org else 'Blue bin', 30, c, 1, a, 'ra')
        else: o.card(x, y, 520, 76, a); o.text(x+32, y+20, 'Waiting for next item', 27, MU, 0, a)
        L((1000, -92, 110), 'Organic', 150, 60, .5, GR); L((778, -92, 110), 'Other', -190, -130, .5, BL)
    if n == 'bins':
        f = tw.fills(t); L((1002, -90, 222), f'IR level sensor  {f[1]:.0f}%', 330, 60, .3, GR); L((778, -90, 222), f'IR level sensor  {f[0]:.0f}%', -330, 90, .6, BL)
    if n == 'cells':
        L((1002, -85, 39), 'Load cell', 60, 110, .2); L((778, -85, 39), 'Load cell', 60, 110, .2)
        x, y = 60, 60; q = float(ss(.8, 1.6, u)); o.card(x, y, 760, 560, a*q); A = a*q; o.text(x+36, y+28, 'Waste monitoring dashboard', 34, WT, 1, A)
        o.text(x+36, y+78, 'System online', 23, GR, 0, A); w_, f, c_ = tw.weights(t), tw.fills(t), tw.counts(t)
        for j, (lb, c, k) in enumerate((('Organic waste', GR, 1), ('Other waste', BL, 0))):
            X = x+36+j*356; Y = y+130; o.d.rounded_rectangle([X, Y, X+332, Y+320], 12, fill=(255, 255, 255, int(16*A))); o.text(X+24, Y+18, lb, 27, c, 1, A)
            o.text(X+24, Y+62, f'{max(0, w_[k]):.0f} g', 58, WT, 1, A); o.text(X+24, Y+142, 'Weight', 22, MU, 0, A)
            o.text(X+24, Y+186, 'Fill level', 24, MU, 0, A); o.text(X+308, Y+186, f'{f[k]:.0f}%', 24, WT, 1, A, 'ra'); o.bar(X+24, Y+226, 284, 14, f[k]/100, c, A)
            o.text(X+24, Y+262, 'Items sorted', 24, MU, 0, A); o.text(X+308, Y+262, str(c_[k]), 24, WT, 1, A, 'ra')
        o.text(x+36, y+486, 'Next collection', 25, MU, 0, A); o.text(x+724, y+486, 'Not required yet' if max(f) < 80 else 'Collect soon', 25, WT, 1, A, 'ra')
    if n == 'full':
        L((85, 0, 675), 'Shredding', -190, -60, .6); L((tw.MOIST_X, 20, 518), 'Sensing', -60, -150, 1.0); L((950, 0, 900), 'AI vision', -200, -20, 1.4); L((890, -60, 300), 'Sorting', 280, -40, 1.8); L((1000, -92, 110), 'Monitoring', 230, 80, 2.2)
    if n == 'end':
        q = float(ss(94.6, 96, t)); 
        if q > 0:
            o.d.rectangle([0, H-250, W, H], fill=NAVY+(int(225*q),)); o.text(W/2, H-158, 'Automated Waste Segregation System', 62, WT, 1, q, 'mm'); o.text(W/2, H-84, 'Smart detection. Accurate sorting. Live monitoring.', 32, MU, 0, q, 'mm')
    return np.asarray(o.im)

XF = .3
def frame(sc, t):
    i = next((k for k, s in enumerate(SH) if s[1] <= t < s[2]), len(SH)-1); sh = SH[i]; feed = boxes = None
    if sh[0] == 'camera':
        sc.update(t); feed = Image.fromarray(sc.feed()); boxes = []
        for it in items():
            px = tw.X_DROP+tw.belt(t)-it.b0
            if it.tl < t < it.te:
                M = it.pose(t); c = np.array([[it.bb[a][0], it.bb[b][1], it.bb[d][2], 1] for a in (0, 1) for b in (0, 1) for d in (0, 1)])@M.T; p = sc.project(c[:, :3])
                boxes.append(([*(p.min(0)-3), *(p.max(0)+3)], it, px))
    view(sc, sh, t); im = sc.shoot()
    if i and t-sh[1] < XF:
        view(sc, SH[i-1], t); old = sc.shoot(); q = float(ss(0, XF, t-sh[1]+1/FPS)); im = (im*q+old*(1-q)).astype(np.uint8); view(sc, sh, t)
    im = overlay(sc, sh, t, im, feed, boxes); k = float(ss(0, .6, t+.05)*(1-ss(99.4, 100, t))); return im if k > .999 else (im*k).astype(np.uint8)

if __name__ == '__main__':
    sc = tw.Scene((W, H)); sc.passes(); sc.update(0); sc.shoot()
    if sys.argv[1] == 'still':
        for t in sys.argv[3:]: Image.fromarray(frame(sc, float(t))).save(f'{sys.argv[2]}/s_{float(t):06.2f}.png')
    else:
        import imageio_ffmpeg
        a, b = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, int(tw.DUR*FPS))
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
              '-an', '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', sys.argv[1]], stdin=subprocess.PIPE)
        for f in range(a, b):
            p.stdin.write(frame(sc, f/FPS).tobytes())
            if f % 150 == 0: print(f, flush=True)
        p.stdin.close(); print('exit', p.wait())
