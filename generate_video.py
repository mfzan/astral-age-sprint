#!/usr/bin/env python3
"""
Astral Age — Episode One: "The First Sigil"
Generates video.mp4 (720x1280, 30 s, 24 fps, H.264 + AAC) entirely from code:
no borrowed footage, art, music, logos or characters. Every pixel is drawn
with numpy/PIL and every sound is synthesized with numpy.

Structure: 8 shots x 3.75 s. The hooded traveller appears in shot 1 and
returns in the final shot, staff raised, the sigil lit above them.
Stills are sampled at the middle of each shot, so every keyframe is a real
frame of a shot that plays.

Run:  python3 generate_video.py
Needs: ffmpeg on PATH, Pillow, numpy. No network.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 720, 1280
FPS = 24
DUR = 30.0
NFRAMES = int(FPS * DUR)
SHOT_LEN = DUR / 8.0
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "video.mp4")
AUDIO_WAV = os.path.join(HERE, "_audio.wav")

rng = np.random.default_rng(1987)

FONT_BIG = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MED = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- helpers
def hexcol(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def smooth_noise(w, h, seed):
    """Soft cloudy noise field, values in [0, 1]."""
    r = np.random.default_rng(seed)
    field = np.zeros((h, w), dtype=np.float32)
    for scale, amp in ((8, 0.55), (16, 0.30), (32, 0.15)):
        small = r.random((scale, int(scale * w / h) + 2)).astype(np.float32)
        img = Image.fromarray((small * 255).astype(np.uint8)).resize(
            (w, h), Image.BICUBIC)
        field += amp * (np.asarray(img, dtype=np.float32) / 255.0)
    field -= field.min()
    field /= field.max()
    return field


def palette_lut(stops):
    """stops: list of (pos, hex) -> (256, 3) uint8 LUT."""
    xs = [p for p, _ in stops]
    cols = np.array([hexcol(c) for _, c in stops], dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.interp(np.linspace(0, 1, 256), xs, cols[:, ch])
    return lut


def sky_and_nebula(top, mid, low, neb_stops, seed):
    """Pre-render one shot's static sky: vertical gradient + nebula clouds."""
    y = np.linspace(0, 1, H)[:, None, None]
    top_a, mid_a, low_a = (np.array(hexcol(c), dtype=np.float32) for c in (top, mid, low))
    sky = np.zeros((H, W, 3), dtype=np.float32)
    upper = y < 0.55
    sky[:] = np.where(upper,
                      top_a + (mid_a - top_a) * np.clip(y / 0.55, 0, 1),
                      mid_a + (low_a - mid_a) * np.clip((y - 0.55) / 0.45, 0, 1))
    neb = smooth_noise(W, H, seed)
    lut = palette_lut(neb_stops)
    neb_rgb = lut[(neb * 255).astype(np.uint8)].astype(np.float32)
    glow = np.clip(neb - 0.45, 0, 1) * 1.6          # bright cores glow
    img = sky * (1 - 0.45 * neb[..., None]) + neb_rgb * (0.45 * neb[..., None])
    img += glow[..., None] * np.array([50, 30, 70], dtype=np.float32)
    # horizon glow band
    hy = int(H * 0.66)
    band = np.exp(-((np.arange(H) - hy) ** 2) / (2 * 90.0 ** 2))[:, None, None]
    img += band * np.array(hexcol(low), dtype=np.float32) * 0.35
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


def vignette():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (x - W / 2) / (W / 2)
    dy = (y - H / 2) / (H / 2)
    d = np.sqrt(dx ** 2 + dy ** 2)
    v = np.clip(1 - 0.38 * np.clip(d - 0.55, 0, None) ** 1.5, 0, 1)
    return (v * 255).astype(np.uint8)


VIGNETTE = vignette()


def apply_vignette(img):
    arr = np.asarray(img).astype(np.float32)
    arr *= (VIGNETTE / 255.0)[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def glow_layer(size, draw_fn, blur=14):
    """Draw bright shapes on a transparent layer, blur, return it."""
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    return layer.filter(ImageFilter.GaussianBlur(blur))


def screen_paste(base, layer):
    """Screen-blend an RGBA glow layer onto an RGB base."""
    if layer.mode != "RGBA":
        layer = layer.convert("RGBA")
    rgb = Image.new("RGB", base.size, (0, 0, 0))
    rgb.paste(layer, (0, 0), layer)
    return ImageChops.screen(base, rgb)


def draw_text_glow(img, cx, y, text, font_path, size, fill, glow_color,
                   tracking=6):
    font = ImageFont.truetype(font_path, size)
    widths = [img_draw_text_width(font, ch) for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = cx - total // 2
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for ch, wch in zip(text, widths):
        d.text((x, y), ch, font=font, fill=fill + (255,))
        x += wch + tracking
    gl = layer.filter(ImageFilter.GaussianBlur(6))
    tint = Image.new("RGBA", img.size, glow_color + (0,))
    tint.putalpha(gl.split()[3].point(lambda a: int(a * 0.55)))
    img.alpha_composite(tint)
    img.alpha_composite(layer)


def img_draw_text_width(font, ch):
    return font.getbbox(ch)[2]


# ---------------------------------------------------------------- sprites
def sun_sprite(d=560):
    """Classic synthwave sun: hot gradient disc with widening slits."""
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    cx = cy = d / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (d / 2)
    t = np.clip(1 - r, 0, 1)
    top = np.array(hexcol("#FFE95C"), dtype=np.float32)
    mid = np.array(hexcol("#FF7B2F"), dtype=np.float32)
    bot = np.array(hexcol("#FF2E88"), dtype=np.float32)
    col = np.where((yy < cy)[..., None],
                   top + (mid - top) * np.clip(1 - t, 0, 1)[..., None],
                   mid + (bot - mid) * np.clip((yy - cy) / (d / 2), 0, 1)[..., None])
    alpha = (r <= 1).astype(np.float32) * 255
    # slits across the lower half, thicker toward the bottom
    for k in range(7):
        y0 = cy + (k + 1) * (d / 2) / 8.0
        thick = 2 + k * 2.4
        alpha[(yy >= y0) & (yy < y0 + thick)] = 0
    arr = np.dstack([np.clip(col, 0, 255), alpha]).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def ringed_planet_sprite(d=420):
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    cx = cy = d / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (d / 2)
    t = np.clip(1 - r, 0, 1)
    top = np.array(hexcol("#B8F1FF"), dtype=np.float32)
    bot = np.array(hexcol("#7A4DFF"), dtype=np.float32)
    col = top * t[..., None] + bot * (1 - t[..., None])
    # horizontal cloud bands
    band = (np.sin(yy / 9.0) * 0.5 + 0.5) * 22
    col += band[..., None] * np.array([1, 0.6, 0.9])
    alpha = (r <= 1).astype(np.float32) * 255
    arr = np.dstack([np.clip(col, 0, 255), alpha]).astype(np.uint8)
    img = Image.fromarray(arr, "RGBA")
    # ring: two tilted ellipses
    ring = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring)
    for wdt, al in ((10, 200), (4, 255)):
        rd.ellipse([cx - d * 0.78, cy - d * 0.20, cx + d * 0.78, cy + d * 0.20],
                   outline=(255, 190, 220, al), width=wdt)
    img.alpha_composite(ring)
    return img.rotate(-18, resample=Image.BICUBIC, center=(cx, cy))


def galaxy_sprite(d=560):
    img = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    rd = ImageDraw.Draw(img)
    r = np.random.default_rng(42)
    cx = cy = d / 2
    for arm in range(2):
        for k in range(260):
            t = k / 260.0
            ang = arm * math.pi + t * 4.4 * math.pi
            rad = 8 + t * (d / 2 - 16)
            spread = r.normal(0, 6 + t * 26)
            x = cx + math.cos(ang) * (rad + spread)
            y = cy + math.sin(ang) * (rad + spread) * 0.62
            s = max(1, int(3.2 - t * 2.0))
            col = (255, 220, 240) if t < 0.25 else ((190, 160, 255) if t < 0.6
                                                   else (120, 200, 255))
            rd.ellipse([x - s, y - s, x + s, y + s], fill=col + (220,))
    # bright core
    core = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    cd = ImageDraw.Draw(core)
    cd.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(255, 240, 220, 255))
    img = Image.alpha_composite(
        img, core.filter(ImageFilter.GaussianBlur(10)))
    img.alpha_composite(core)
    return img


def torus_sprite(d=460):
    """Chrome torus: metallic bands clipped to an annulus + neon rim."""
    yy, xx = np.mgrid[0:d, 0:d].astype(np.float32)
    cx = cy = d / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (d / 2)
    ring = (r > 0.55) & (r <= 0.95)
    # metallic vertical bands + top light
    metal = 0.5 + 0.5 * np.sin(xx / 26.0 + np.sin(yy / 60.0) * 2.0)
    light = np.clip(1 - (yy / d), 0, 1) ** 1.5
    v = (60 + 170 * metal * (0.4 + 0.6 * light))
    col = np.stack([v * 0.95, v * 0.97, v * 1.05], axis=-1)
    alpha = ring.astype(np.float32) * 255
    arr = np.dstack([np.clip(col, 0, 255), alpha]).astype(np.uint8)
    img = Image.fromarray(arr, "RGBA")
    rim = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rim)
    rd.ellipse([cx - d * 0.475, cy - d * 0.475, cx + d * 0.475, cy + d * 0.475],
               outline=(255, 46, 136, 255), width=5)
    rd.ellipse([cx - d * 0.275, cy - d * 0.275, cx + d * 0.275, cy + d * 0.275],
               outline=(41, 230, 255, 255), width=4)
    img.alpha_composite(rim.filter(ImageFilter.GaussianBlur(1)))
    return img


SUN = sun_sprite()
PLANET = ringed_planet_sprite()
GALAXY = galaxy_sprite()
TORUS = torus_sprite()


# ---------------------------------------------------------------- elements
def make_stars(n, seed, ymax=0.66):
    r = np.random.default_rng(seed)
    xs = r.random(n) * W
    ys = r.random(n) * H * ymax
    sz = r.choice([1, 1, 2, 2, 3], size=n, p=[0.4, 0.3, 0.15, 0.1, 0.05])
    br = r.uniform(0.5, 1.0, size=n)
    ph = r.uniform(0, 2 * math.pi, size=n)
    sp = r.uniform(0.6, 2.2, size=n)
    return list(zip(xs, ys, sz, br, ph, sp))


def draw_stars(img, stars, t):
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for x, y, s, br, ph, sp in stars:
        a = int(255 * br * (0.55 + 0.45 * math.sin(t * sp + ph)))
        d.ellipse([x - s, y - s, x + s, y + s], fill=(255, 255, 255, a))
    img.alpha_composite(ov)


def draw_grid(img, t, horizon=0.66, color=(255, 46, 136), speed=0.35):
    """Chrome perspective grid floor, scrolling toward the viewer."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    hy = int(H * horizon)
    vx = W // 2
    # verticals converging on the vanishing point
    for i in range(-9, 10):
        xb = vx + i * 170
        d.line([(vx, hy), (xb, H)], fill=color + (150,), width=2)
    # horizontals rushing forward
    n = 9
    frac = (t * speed) % 1.0
    for k in range(n):
        z = (k + frac) / n
        y = hy + (H - hy) * z * z
        a = int(60 + 170 * z)
        d.line([(0, y), (W, y)], fill=color + (a,), width=max(1, int(1 + z * 2)))
    glow = ov.filter(ImageFilter.GaussianBlur(3))
    img.alpha_composite(glow)
    img.alpha_composite(ov)


def draw_traveller(img, cx, base_y, s, t, staff_raised=False,
                   rim=(41, 230, 255), orb=(255, 210, 90), bob=True):
    """Hooded traveller silhouette. s = cloak height in px."""
    bob_y = math.sin(t * 1.6) * 4 if bob else 0
    base_y += bob_y
    cloak = (10, 6, 24)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # cloak: shoulders to flared hem
    d.polygon([(cx - 0.15 * s, base_y - 0.80 * s),
               (cx + 0.15 * s, base_y - 0.80 * s),
               (cx + 0.30 * s, base_y - 0.02 * s),
               (cx + 0.22 * s, base_y),
               (cx - 0.22 * s, base_y),
               (cx - 0.30 * s, base_y - 0.02 * s)], fill=cloak + (255,))
    # hood
    d.ellipse([cx - 0.15 * s, base_y - 1.02 * s, cx + 0.15 * s, base_y - 0.70 * s],
              fill=cloak + (255,))
    # face shadow
    d.ellipse([cx - 0.085 * s, base_y - 0.97 * s, cx + 0.085 * s, base_y - 0.76 * s],
              fill=(2, 2, 8, 255))
    # glowing eyes
    for ex in (-0.038, 0.038):
        d.ellipse([cx + ex * s - 3, base_y - 0.885 * s - 3,
                   cx + ex * s + 3, base_y - 0.885 * s + 3],
                  fill=(150, 240, 255, 255))
    # staff
    if staff_raised:
        top = (cx + 0.34 * s, base_y - 1.28 * s)
        hand = (cx + 0.22 * s, base_y - 0.62 * s)
    else:
        top = (cx + 0.27 * s, base_y - 1.18 * s)
        hand = (cx + 0.24 * s, base_y - 0.50 * s)
    d.line([hand, top], fill=(30, 24, 48, 255), width=max(3, int(s * 0.02)))
    # rim light on the sun side
    d.line([(cx - 0.15 * s, base_y - 0.80 * s),
            (cx - 0.30 * s, base_y - 0.02 * s)], fill=rim + (220,), width=3)
    d.arc([cx - 0.15 * s, base_y - 1.02 * s, cx + 0.15 * s, base_y - 0.70 * s],
          start=140, end=250, fill=rim + (220,), width=3)
    img.alpha_composite(layer)
    # orb glow + core (screen blended so it blooms)
    gl = glow_layer(img.size, lambda g: g.ellipse(
        [top[0] - 0.055 * s, top[1] - 0.055 * s,
         top[0] + 0.055 * s, top[1] + 0.055 * s], fill=orb + (255,)), blur=18)
    base = img.convert("RGB")
    base = screen_paste(base, gl)
    img.paste(base, (0, 0))
    d2 = ImageDraw.Draw(img)
    d2.ellipse([top[0] - 0.032 * s, top[1] - 0.032 * s,
                top[0] + 0.032 * s, top[1] + 0.032 * s],
               fill=(255, 250, 225, 255))
    return top  # orb position, for beams


def draw_sigil(img, cx, cy, r, t, color=(255, 210, 90), spin=0.25):
    """Glowing magic circle: rings, rotating star polygon, rune ticks."""
    def shapes(g):
        g.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color + (255,), width=5)
        g.ellipse([cx - r * 0.78, cy - r * 0.78, cx + r * 0.78, cy + r * 0.78],
                  outline=color + (200,), width=3)
        pts = []
        for k in range(5):
            ang = -math.pi / 2 + k * 2 * math.pi / 5 + t * spin
            pts.append((cx + math.cos(ang) * r * 0.62,
                        cy + math.sin(ang) * r * 0.62))
        g.polygon(pts, outline=color + (230,), width=3)
        for k in range(12):
            ang = k * math.pi / 6 - t * spin * 0.5
            x0 = cx + math.cos(ang) * r * 0.88
            y0 = cy + math.sin(ang) * r * 0.88
            x1 = cx + math.cos(ang) * r * 1.02
            y1 = cy + math.sin(ang) * r * 1.02
            g.line([(x0, y0), (x1, y1)], fill=color + (255,), width=4)
        g.ellipse([cx - r * 0.10, cy - r * 0.10, cx + r * 0.10, cy + r * 0.10],
                  fill=color + (255,))
    gl = glow_layer(img.size, shapes, blur=16)
    base = img.convert("RGB")
    base = screen_paste(base, gl)
    img.paste(base, (0, 0))
    crisp = Image.new("RGBA", img.size, (0, 0, 0, 0))
    shapes(ImageDraw.Draw(crisp))
    img.alpha_composite(crisp)


def draw_crystal(img, cx, base_y, w, h, t, hue=(120, 230, 255)):
    """One glowing faceted crystal."""
    top_y = base_y - h
    pts = [(cx - w * 0.5, base_y), (cx - w * 0.42, base_y - h * 0.55),
           (cx, top_y), (cx + w * 0.42, base_y - h * 0.55), (cx + w * 0.5, base_y)]
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon(pts, fill=(hue[0] // 4, hue[1] // 4, hue[2] // 3, 235))
    d.polygon([(cx - w * 0.18, base_y - h * 0.08), (cx - w * 0.14, base_y - h * 0.5),
               (cx, top_y + 6), (cx + w * 0.14, base_y - h * 0.5),
               (cx + w * 0.18, base_y - h * 0.08)],
              fill=(hue[0] // 2 + 60, hue[1] // 2 + 60, 255, 255))
    d.line([pts[1], pts[2], pts[3]], fill=(255, 255, 255, 255), width=3)
    d.line([pts[0], pts[1]], fill=hue + (255,), width=2)
    d.line([pts[3], pts[4]], fill=hue + (255,), width=2)
    gl = layer.filter(ImageFilter.GaussianBlur(10))
    base = img.convert("RGB")
    base = screen_paste(base, gl)
    img.paste(base, (0, 0))
    img.alpha_composite(layer)


def draw_pyramid(img, cx, base_y, size, t, edge=(255, 46, 136)):
    """Wireframe chrome pyramid on the horizon."""
    apex = (cx, base_y - size)
    left = (cx - size * 0.75, base_y)
    right = (cx + size * 0.75, base_y)
    mid = (cx, base_y - size * 0.18)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.polygon([apex, left, right], fill=(20, 10, 40, 200))
    d.line([apex, left], fill=edge + (255,), width=3)
    d.line([apex, right], fill=(41, 230, 255, 255), width=3)
    d.line([left, right], fill=edge + (200,), width=2)
    d.line([apex, mid], fill=(255, 255, 255, 180), width=2)
    d.line([left, mid], fill=edge + (160,), width=2)
    d.line([right, mid], fill=(41, 230, 255, 160), width=2)
    img.alpha_composite(layer.filter(ImageFilter.GaussianBlur(1)))
    img.alpha_composite(layer)


def draw_cliff(img, t):
    """Dark cliff ledge across the lower third."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    pts = [(0, H), (0, 1010), (120, 985), (260, 1005), (430, 970),
           (560, 995), (720, 960), (720, H)]
    d.polygon(pts, fill=(16, 12, 34, 255))
    d.line(pts[1:-1], fill=(255, 120, 160, 160), width=2)
    img.alpha_composite(layer)


# ---------------------------------------------------------------- shots
NEB = [(0.0, "#2A0A4A"), (0.35, "#7A2E8F"), (0.65, "#FF2E88"), (1.0, "#FFB347")]

BASES = [
    sky_and_nebula("#12042E", "#4B1A6E", "#FF7B2F", NEB, 11),
    sky_and_nebula("#0A1030", "#2A1A6E", "#FF2E88",
                   [(0.0, "#0A1A4A"), (0.4, "#2E4A8F"), (0.7, "#7A2E8F"),
                    (1.0, "#29E6FF")], 22),
    sky_and_nebula("#1A0B2E", "#5B1A6E", "#29E6FF",
                   [(0.0, "#1A0B3A"), (0.4, "#5B2E8F"), (0.7, "#B82E8F"),
                    (1.0, "#29E6FF")], 33),
    sky_and_nebula("#160430", "#6E1A5B", "#FF2E88",
                   [(0.0, "#2A0A3A"), (0.4, "#8F2E6E"), (0.7, "#FF2E88"),
                    (1.0, "#FFB347")], 44),
    sky_and_nebula("#0B1030", "#3A1A6E", "#FFD166",
                   [(0.0, "#1A103A"), (0.4, "#6E4A2E"), (0.7, "#FFD166"),
                    (1.0, "#FFF3C4")], 55),
    sky_and_nebula("#0A0B30", "#1A3A6E", "#FF7B2F",
                   [(0.0, "#0A1A4A"), (0.4, "#2E6E8F"), (0.7, "#FF7B2F"),
                    (1.0, "#29E6FF")], 66),
    sky_and_nebula("#050818", "#241A4E", "#7A4DFF",
                   [(0.0, "#050818"), (0.4, "#241A4E"), (0.7, "#7A4DFF"),
                    (1.0, "#C4B5FD")], 77),
    sky_and_nebula("#12042E", "#4B1A6E", "#FF7B2F",
                   [(0.0, "#2A0A4A"), (0.35, "#8F2E6E"), (0.65, "#FF7B2F"),
                    (1.0, "#FFD166")], 88),
]

STARS = [make_stars(420, 100 + i) for i in range(8)]
PARTICLES = [(float(x), float(s), float(p)) for x, s, p in
             zip(rng.uniform(120, 600, 60), rng.uniform(0.10, 0.22, 60),
                 rng.uniform(0, 1, 60))]


def shot_0(img, u, t):  # ARRIVAL — sun, traveller, title
    draw_stars(img, STARS[0], t)
    d = 560 + int(10 * math.sin(t * 0.8))
    sun = SUN.resize((d, d), Image.LANCZOS)
    img.alpha_composite(sun, (W // 2 - d // 2, 640 - d // 2))
    draw_grid(img, t, color=(255, 46, 136))
    draw_traveller(img, 360, 1120, 430, t)
    draw_text_glow(img, 360, 150, "ASTRAL AGE", FONT_BIG, 66,
                   (255, 240, 200), (255, 120, 60))
    draw_text_glow(img, 360, 245, "EPISODE ONE · THE FIRST SIGIL",
                   FONT_MED, 26, (180, 240, 255), (41, 230, 255))


def shot_1(img, u, t):  # THE PLAIN — ringed planet, traveller walks
    draw_stars(img, STARS[1], t)
    img.alpha_composite(PLANET.resize((300, 300), Image.LANCZOS), (390, 90))
    draw_grid(img, t, color=(41, 230, 255))
    draw_pyramid(img, 150, 850, 120, t)
    draw_sigil(img, 580, 830, 65, t * 0.5, color=(255, 46, 136), spin=0.15)
    cx = int(140 + u * 440)
    draw_traveller(img, cx, 1060, 300, t)


def shot_2(img, u, t):  # THE FACE — hooded close-up, halo sigil
    draw_stars(img, STARS[2], t)
    draw_sigil(img, 360, 400, 250, t * 0.4, color=(41, 230, 255), spin=0.12)
    draw_traveller(img, 360, 1200, 720, t, rim=(255, 120, 200))
    draw_grid(img, t, horizon=0.86, color=(255, 46, 136))


def shot_3(img, u, t):  # CRYSTAL GARDEN
    draw_stars(img, STARS[3], t)
    draw_grid(img, t, color=(255, 46, 136))
    draw_crystal(img, 130, 1150, 150, 420 + int(12 * math.sin(t)), t)
    draw_crystal(img, 600, 1180, 170, 500, t, hue=(255, 120, 220))
    draw_crystal(img, 250, 1120, 100, 260, t, hue=(180, 160, 255))
    draw_traveller(img, 360, 1120, 330, t)


def shot_4(img, u, t):  # THE RITUAL — great sigil, beam, rising sparks
    draw_stars(img, STARS[4], t)
    draw_sigil(img, 360, 430, 290, t, color=(255, 210, 90), spin=0.25)
    draw_grid(img, t, color=(255, 210, 90))
    orb = draw_traveller(img, 360, 1080, 380, t, staff_raised=True,
                         orb=(255, 210, 90))
    # beam from the staff orb up into the sigil: soft glow + crisp core
    beam = glow_layer(img.size, lambda g: g.line(
        [orb, (360, 430)], fill=(255, 230, 140, 255), width=22), blur=12)
    base = img.convert("RGB")
    img.paste(screen_paste(base, beam), (0, 0))
    dbeam = ImageDraw.Draw(img)
    dbeam.line([orb, (360, 430)], fill=(255, 244, 200, 255), width=5)
    # rising sparks
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for x, sp, ph in PARTICLES:
        yy = 1050 - ((t * sp + ph) % 1.0) * 620
        a = int(200 * (1 - (1050 - yy) / 620))
        d.ellipse([x - 2, yy - 2, x + 2, yy + 2], fill=(255, 220, 140, max(a, 0)))
    img.alpha_composite(ov)


def shot_5(img, u, t):  # CHROME SKY — floating torus + pyramid
    draw_stars(img, STARS[5], t)
    tor = TORUS.rotate(int(8 * math.sin(t * 0.7)), resample=Image.BICUBIC,
                       center=(230, 230))
    img.alpha_composite(tor, (130, 180))
    small = TORUS.resize((220, 220), Image.LANCZOS).rotate(
        int(-14 * math.sin(t * 0.5 + 1)), resample=Image.BICUBIC,
        center=(110, 110))
    img.alpha_composite(small, (430, 620))
    draw_pyramid(img, 180, 900, 120, t)
    draw_grid(img, t, color=(255, 123, 47))
    draw_traveller(img, 360, 1120, 260, t, rim=(255, 123, 47))


def shot_6(img, u, t):  # THE CLIFF — galaxy, planet rise, shooting star
    draw_stars(img, STARS[6], t)
    gal = GALAXY.rotate(int(t * 2.2), resample=Image.BICUBIC, center=(280, 280))
    img.alpha_composite(gal, (80, 60))
    py = int(560 - u * 60)
    img.alpha_composite(PLANET.resize((220, 220), Image.LANCZOS), (30, py))
    # shooting star
    hx, hy = 90 + u * 540, 150 + u * 170
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.line([(hx, hy), (hx - 150, hy - 48)], fill=(255, 255, 255, 230), width=3)
    d.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=(255, 255, 255, 255))
    img.alpha_composite(ov.filter(ImageFilter.GaussianBlur(1)))
    img.alpha_composite(ov)
    draw_cliff(img, t)
    draw_traveller(img, 360, 990, 330, t)


def shot_7(img, u, t):  # THE RETURN — traveller remembered, sigil lit
    draw_stars(img, STARS[7], t)
    d = 560 + int(8 * math.sin(t * 0.8 + 2))
    sun = SUN.resize((d, d), Image.LANCZOS)
    img.alpha_composite(sun, (W // 2 - d // 2, 620 - d // 2))
    draw_sigil(img, 360, 420, 120, t, color=(255, 210, 90), spin=0.2)
    draw_grid(img, t, color=(255, 210, 90))
    orb = draw_traveller(img, 360, 1120, 430, t, staff_raised=True,
                         orb=(255, 210, 90))
    # light rays fanning from the orb
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dd = ImageDraw.Draw(ov)
    for k in range(9):
        ang = -math.pi / 2 + (k - 4) * 0.16
        x1 = orb[0] + math.cos(ang) * 420
        y1 = orb[1] + math.sin(ang) * 420
        dd.line([orb, (x1, y1)], fill=(255, 230, 140, 60), width=4)
    img.alpha_composite(ov.filter(ImageFilter.GaussianBlur(4)))
    draw_text_glow(img, 360, 130, "ASTRAL AGE", FONT_BIG, 54,
                   (255, 240, 200), (255, 120, 60))
    draw_text_glow(img, 360, 205, "THE JOURNEY BEGINS", FONT_MED, 26,
                   (180, 240, 255), (41, 230, 255))


SHOT_FNS = [shot_0, shot_1, shot_2, shot_3, shot_4, shot_5, shot_6, shot_7]


def render_frame(shot, u, t):
    img = BASES[shot].copy().convert("RGBA")
    SHOT_FNS[shot](img, u, t)
    return apply_vignette(img.convert("RGB"))


# ---------------------------------------------------------------- audio
def synth_audio():
    import wave
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    sig = np.zeros(n, dtype=np.float64)
    chords = [
        [110.00, 130.81, 164.81, 246.94],   # Am9
        [87.31, 110.00, 130.81, 164.81],    # Fmaj7
        [130.81, 164.81, 196.00, 246.94],   # Cmaj7
        [98.00, 123.47, 146.83, 220.00],    # Gadd9
    ]
    chord_len = DUR / 4
    for ci, freqs in enumerate(chords):
        start = int(ci * chord_len * sr)
        seg_len = int((chord_len + 1.2) * sr)
        end = min(start + seg_len, n)
        lt = np.arange(end - start) / sr
        env = np.ones(end - start)
        atk = int(1.4 * sr)
        env[:atk] = np.linspace(0, 1, atk)
        rel = int(1.6 * sr)
        env[-rel:] *= 0.5 * (1 + np.cos(np.linspace(0, math.pi, rel)))
        lfo = 1 + 0.12 * np.sin(2 * math.pi * 0.11 * lt + ci)
        for f in freqs:
            voice = (np.sin(2 * np.pi * f * lt)
                     + 0.4 * np.sin(2 * np.pi * 2 * f * lt)
                     + 0.18 * np.sin(2 * np.pi * 3 * f * lt))
            voice += 0.5 * np.sin(2 * np.pi * f * 1.0015 * lt)
            sig[start:end] += 0.16 * voice * env * lfo
        sig[start:end] += 0.22 * np.sin(2 * np.pi * (freqs[0] / 2) * lt) * env
    # sparkle arpeggio, pentatonic, quiet
    scale = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1174.66]
    r = np.random.default_rng(7)
    step = 0.45
    k = 0
    while k * step < DUR:
        f = scale[r.integers(0, len(scale))]
        s0 = int(k * step * sr)
        ln = int(1.8 * sr)
        e0 = min(s0 + ln, n)
        lt = np.arange(e0 - s0) / sr
        env = np.exp(-lt * 2.2)
        sig[s0:e0] += 0.07 * (np.sin(2 * np.pi * f * lt)
                              + 0.3 * np.sin(2 * np.pi * 2 * f * lt)) * env
        k += 1
    sig /= np.max(np.abs(sig))
    sig *= 0.85
    stereo = np.stack([sig, np.roll(sig, int(0.006 * sr))], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(AUDIO_WAV, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------- main
def verify_output(path):
    """Guard: the finished file must be a vertical H.264 + audio MP4,
    30-90 s long, at the resolution this program renders."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_name,codec_type,width,height",
         "-show_entries", "format=duration",
         "-of", "json", path],
        capture_output=True, text=True, check=True)
    import json as _json
    info = _json.loads(probe.stdout)
    dur = float(info["format"]["duration"])
    assert 30.0 <= dur <= 90.0, f"duration {dur}s outside 30-90 s"
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(video) == 1 and video[0]["codec_name"] == "h264", "need H.264"
    assert video[0]["width"] == W and video[0]["height"] == H, \
        f"need {W}x{H}, got {video[0]['width']}x{video[0]['height']}"
    assert video[0]["height"] > video[0]["width"], "video must be vertical"
    assert len(audio) >= 1, "video needs a sound track"
    size = os.path.getsize(path)
    assert size <= 100 * 1024 * 1024, f"video over 100 MiB: {size}"
    print(f"verified: {dur:.1f}s {W}x{H} h264+aac {size/1e6:.1f} MB",
          file=sys.stderr)


def main():
    assert W == 720 and H == 1280, "vertical 720x1280 required"
    assert 30.0 <= DUR <= 90.0, "duration must be 30-90 s"
    assert NFRAMES == int(FPS * DUR)
    synth_audio()
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", AUDIO_WAV,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium", "-movflags", "+faststart",
           "-c:a", "aac", "-b:a", "128k", "-shortest", OUT]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(NFRAMES):
        tt = f / FPS
        shot = min(7, int(tt // SHOT_LEN))
        u = (tt - shot * SHOT_LEN) / SHOT_LEN
        frame = render_frame(shot, u, tt)
        try:
            proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            break
        if f % 120 == 0:
            print(f"frame {f}/{NFRAMES} (shot {shot})", file=sys.stderr)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with code {rc}")
    verify_output(OUT)
    print(os.path.abspath(OUT))


if __name__ == "__main__":
    main()
