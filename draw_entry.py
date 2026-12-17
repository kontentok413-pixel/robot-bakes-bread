#!/usr/bin/env python3
"""Procedural artwork generator for 'Robot Bakes Bread' (1024x1024 PNG)."""

from __future__ import annotations

import math
import random
import struct
import zlib
from pathlib import Path

try:
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

    HAS_PIL = True
except ImportError:
    HAS_PIL = False


OUTPUT_SIZE = 1024
SCALE = 2
W = OUTPUT_SIZE * SCALE
H = OUTPUT_SIZE * SCALE


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
    )


def cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 24,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (
            (u**3) * p0[0]
            + 3 * (u**2) * t * p1[0]
            + 3 * u * (t**2) * p2[0]
            + (t**3) * p3[0]
        )
        y = (
            (u**3) * p0[1]
            + 3 * (u**2) * t * p1[1]
            + 3 * u * (t**2) * p2[1]
            + (t**3) * p3[1]
        )
        pts.append((x, y))
    return pts


def closed_spline_from_segments(
    segments: list[
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
    ],
    steps_per_seg: int = 28,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for seg in segments:
        chunk = cubic_bezier(seg[0], seg[1], seg[2], seg[3], steps=steps_per_seg)
        pts.extend(chunk[:-1])
    return pts


def new_layer(fill_rgb: tuple[int, int, int] = (255, 248, 238)) -> "Image.Image":
    """Creates an RGBA layer whose transparent pixels carry fill_rgb to avoid dark blur fringes."""
    return Image.new("RGBA", (W, H), (*fill_rgb, 0))


def blur_clean(img: "Image.Image", radius: float) -> "Image.Image":
    """Blurs an RGBA layer without dark (0,0,0) edge halos using premultiplied-alpha RGB/A blur."""
    if radius <= 0:
        return img
    r, g, b, a = img.split()
    a_blur = a.filter(ImageFilter.GaussianBlur(radius))
    # Premultiply-safe approximation: blur RGB on a non-black-fringed layer.
    r_blur = r.filter(ImageFilter.GaussianBlur(radius))
    g_blur = g.filter(ImageFilter.GaussianBlur(radius))
    b_blur = b.filter(ImageFilter.GaussianBlur(radius))
    return Image.merge("RGBA", (r_blur, g_blur, b_blur, a_blur))


def make_vertical_gradient(
    width: int, height: int, stops: list[tuple[float, tuple[int, int, int]]]
) -> "Image.Image":
    img = Image.new("RGBA", (1, height))
    px = img.load()
    for y in range(height):
        t = y / max(1, height - 1)
        color = stops[-1][1]
        for i in range(len(stops) - 1):
            t0, c0 = stops[i]
            t1, c1 = stops[i + 1]
            if t0 <= t <= t1:
                local_t = (t - t0) / max(1e-6, t1 - t0)
                color = lerp_color(c0, c1, local_t)
                break
        px[0, y] = (*color, 255)
    return img.resize((width, height), Image.Resampling.BILINEAR)


def make_radial_glow(
    size: int,
    inner_rgba: tuple[int, int, int, int],
    outer_rgba: tuple[int, int, int, int],
    power: float = 1.6,
) -> "Image.Image":
    k = 128
    img = Image.new("RGBA", (k, k))
    px = img.load()
    half = (k - 1) * 0.5
    for y in range(k):
        for x in range(k):
            dx = (x - half) / half
            dy = (y - half) / half
            d = min(1.0, math.hypot(dx, dy))
            t = d**power
            px[x, y] = (
                int(round(lerp(inner_rgba[0], outer_rgba[0], t))),
                int(round(lerp(inner_rgba[1], outer_rgba[1], t))),
                int(round(lerp(inner_rgba[2], outer_rgba[2], t))),
                int(round(lerp(inner_rgba[3], outer_rgba[3], t))),
            )
    return img.resize((size, size), Image.Resampling.BILINEAR)


def paste_glow(
    canvas: "Image.Image",
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int],
    alpha: int,
    power: float = 1.8,
) -> None:
    d = max(4, int(round(radius * 2)))
    glow = make_radial_glow(d, (*color, alpha), (*color, 0), power=power)
    canvas.alpha_composite(glow, (int(round(cx - radius)), int(round(cy - radius))))


def draw_masked_shading(
    canvas: "Image.Image",
    mask: "Image.Image",
    base_color: tuple[int, int, int],
    highlight_center: tuple[float, float],
    highlight_radius: float,
    highlight_color: tuple[int, int, int],
    shadow_color: tuple[int, int, int],
    rim_offset: tuple[float, float] = (10.0, 8.0),
    rim_color: tuple[int, int, int, int] = (255, 244, 214, 150),
    rim_blur: float = 7.0,
    edge_ao_color: tuple[int, int, int, int] = (138, 108, 86, 75),
) -> None:
    """Fills a silhouette mask with smooth 3D shading, key highlight, rim light, and subtle edge AO."""
    layer = Image.new("RGBA", canvas.size, (*base_color, 255))

    # Underside / bottom-right form shadow gradient
    shadow_overlay = Image.new("RGBA", canvas.size, (*shadow_color, 255))
    grad = make_vertical_gradient(
        canvas.width,
        canvas.height,
        [
            (0.0, (0, 0, 0)),
            (0.45, (35, 35, 35)),
            (1.0, (190, 190, 190)),
        ],
    ).convert("L")
    layer = Image.composite(shadow_overlay, layer, grad)

    # Soft directional key highlight (same RGB on outer transparent edge -> no halo)
    hi = make_radial_glow(
        max(8, int(round(highlight_radius * 2))),
        (*highlight_color, 215),
        (*highlight_color, 0),
        power=1.45,
    )
    hi_layer = new_layer(highlight_color)
    hi_layer.alpha_composite(
        hi,
        (
            int(round(highlight_center[0] - highlight_radius)),
            int(round(highlight_center[1] - highlight_radius)),
        ),
    )
    layer = Image.alpha_composite(layer, hi_layer)

    # Subtle inner edge ambient occlusion to separate light cream forms cleanly from warm wall
    if edge_ao_color[3] > 0:
        blurred_mask = mask.filter(ImageFilter.GaussianBlur(8))
        ao_edge = ImageChops.subtract(mask, blurred_mask)
        ao_tint = Image.new("RGBA", canvas.size, edge_ao_color)
        ao_alpha = ao_edge.point(lambda p: min(255, int(p * 1.9 * (edge_ao_color[3] / 255.0))))
        ao_tint.putalpha(ao_alpha)
        layer = Image.alpha_composite(layer, ao_tint)

    # Warm rim light facing the window on top-left
    if rim_color[3] > 0:
        shifted = ImageChops.offset(mask, int(round(rim_offset[0])), int(round(rim_offset[1])))
        rim_edge = ImageChops.subtract(mask, shifted)
        if rim_blur > 0:
            rim_edge = rim_edge.filter(ImageFilter.GaussianBlur(rim_blur))
        rim_tint = Image.new("RGBA", canvas.size, rim_color)
        rim_alpha = rim_edge.point(lambda p: int(p * (rim_color[3] / 255.0)))
        rim_tint.putalpha(rim_alpha)
        layer = Image.alpha_composite(layer, rim_tint)

    layer.putalpha(mask)
    canvas.alpha_composite(layer)


def build_background(canvas: "Image.Image") -> None:
    """Renders warm cozy kitchen backdrop: sunlit wall, airy window, soft whisk, and oak counter."""
    wall = make_vertical_gradient(
        W,
        H,
        [
            (0.0, (254, 237, 212)),
            (0.45, (244, 213, 177)),
            (0.76, (224, 181, 140)),
            (1.0, (194, 145, 105)),
        ],
    )
    canvas.alpha_composite(wall)

    # Smooth gentle warmth behind center hero (wide, soft, no sharp circle boundary)
    paste_glow(canvas, 760, 620, 1550, (255, 248, 228), 85, power=1.2)

    # Subtle kitchen wainscot / tile band behind counter
    tile_layer = new_layer((238, 206, 174))
    td = ImageDraw.Draw(tile_layer)
    td.rectangle([0, 1140, W, 1525], fill=(236, 201, 166, 130))
    td.rectangle([0, 1132, W, 1144], fill=(210, 168, 130, 165))
    td.rectangle([0, 1144, W, 1152], fill=(252, 232, 204, 120))
    for x in range(120, W, 240):
        td.line([(x, 1148), (x, 1525)], fill=(212, 172, 136, 70), width=3)
    td.line([(0, 1330), (W, 1330)], fill=(212, 172, 136, 70), width=3)
    canvas.alpha_composite(tile_layer)

    # Cozy soft-focus kitchen window on upper-left (clean, warm, zero dark halos)
    win = new_layer((252, 242, 226))
    wd = ImageDraw.Draw(win)
    # Soft drop shadow behind frame
    wd.rounded_rectangle([46, 104, 512, 922], radius=26, fill=(198, 154, 116, 110))
    # Cream wooden window casing
    wd.rounded_rectangle([54, 110, 498, 904], radius=22, fill=(250, 238, 220, 235))
    # Warm sunlit window panes with gentle diagonal glass sheen
    pane_coords = [
        (90, 148, 270, 488),
        (294, 148, 462, 488),
        (90, 512, 270, 852),
        (294, 512, 462, 852),
    ]
    for x0, y0, x1, y1 in pane_coords:
        wd.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=(255, 250, 232, 250))
        wd.polygon(
            [(x0 + 18, y0 + 12), (x0 + 72, y0 + 12), (x0 + 20, y1 - 40), (x0 + 12, y1 - 95)],
            fill=(255, 255, 248, 115),
        )
    # Window sill
    wd.rounded_rectangle([28, 888, 532, 932], radius=14, fill=(242, 222, 194, 240))
    win = blur_clean(win, 3.5)
    canvas.alpha_composite(win)

    # Single understated hanging copper whisk on upper-right wall (softly out of focus)
    utensil = new_layer((210, 155, 112))
    ud = ImageDraw.Draw(utensil)
    ux = 1775
    ud.ellipse([ux - 14, 192, ux + 14, 220], fill=(168, 115, 76, 175))
    ud.arc([ux - 15, 200, ux + 15, 242], 180, 360, fill=(178, 116, 75, 175), width=7)
    ud.rounded_rectangle([ux - 17, 234, ux + 17, 465], radius=13, fill=(184, 114, 72, 175))
    ud.rounded_rectangle([ux - 21, 452, ux + 21, 478], radius=8, fill=(158, 92, 54, 180))
    for dx in (-42, -21, 0, 21, 42):
        ud.arc(
            [ux - abs(dx) - 18, 468, ux + abs(dx) + 18, 660],
            0,
            180,
            fill=(192, 132, 88, 160),
            width=6,
        )
        ud.line([(ux + dx * 0.25, 476), (ux + dx, 566)], fill=(192, 132, 88, 160), width=5)
    utensil = blur_clean(utensil, 4.2)
    canvas.alpha_composite(utensil)

    # Warm diagonal morning sunbeam from window across loaf & robot
    beam = new_layer((255, 246, 215))
    bd = ImageDraw.Draw(beam)
    bd.polygon(
        [(130, 130), (485, 130), (1860, 1520), (740, 1860)],
        fill=(255, 246, 212, 48),
    )
    bd.polygon(
        [(210, 220), (460, 220), (1490, 1460), (920, 1650)],
        fill=(255, 250, 228, 42),
    )
    beam = blur_clean(beam, 64)
    canvas.alpha_composite(beam)

    # Wooden kitchen countertop
    counter = make_vertical_gradient(
        W,
        H - 1510,
        [
            (0.0, (214, 160, 110)),
            (0.14, (196, 139, 90)),
            (0.65, (169, 114, 70)),
            (1.0, (142, 92, 54)),
        ],
    )
    canvas.alpha_composite(counter, (0, 1510))

    cd = ImageDraw.Draw(canvas, "RGBA")
    cd.rectangle([0, 1506, W, 1515], fill=(142, 92, 54, 135))
    cd.rectangle([0, 1515, W, 1525], fill=(242, 198, 148, 135))

    # Soft painterly wood grain tones on counter
    rng = random.Random(42)
    for i in range(16):
        y0 = 1550 + i * 31 + rng.randint(-6, 6)
        alpha = rng.randint(10, 22)
        col = (128, 78, 44, alpha) if i % 2 == 0 else (232, 182, 134, alpha)
        cd.line([(0, y0), (W, y0 + rng.randint(-8, 8))], fill=col, width=rng.randint(3, 7))

    # Tiny background wooden rolling pin on far lower-left for subtle scale cue (halo-free!)
    pin = new_layer((214, 164, 112))
    pd = ImageDraw.Draw(pin)
    pd.ellipse([36, 1602, 412, 1712], fill=(116, 68, 36, 62))
    pd.rounded_rectangle([24, 1552, 354, 1662], radius=48, fill=(214, 164, 112, 235))
    pd.rounded_rectangle([342, 1586, 448, 1626], radius=18, fill=(184, 128, 78, 235))
    pd.rounded_rectangle([46, 1564, 332, 1592], radius=14, fill=(242, 202, 154, 115))
    pin = blur_clean(pin, 2.5)
    canvas.alpha_composite(pin)


def draw_counter_shadows_and_flour(canvas: "Image.Image") -> None:
    """Draws soft grounded robot shadow and organic spilled flour on the countertop."""
    sh = new_layer((78, 42, 20))
    sd = ImageDraw.Draw(sh)
    sd.ellipse([705, 1608, 1365, 1738], fill=(82, 44, 22, 110))
    sd.ellipse([828, 1626, 1002, 1690], fill=(60, 28, 14, 130))
    sd.ellipse([1046, 1626, 1220, 1690], fill=(60, 28, 14, 130))
    sh = blur_clean(sh, 18)
    canvas.alpha_composite(sh)

    # Organic drifted flour powder around the robot's feet
    fl = new_layer((254, 249, 241))
    fd = ImageDraw.Draw(fl)
    rng = random.Random(101)
    puffs = [
        (760, 1682, 145, 42, 125),
        (1275, 1692, 165, 48, 120),
        (1024, 1712, 230, 52, 110),
        (640, 1742, 85, 24, 85),
        (1425, 1736, 92, 26, 90),
    ]
    for px, py, rx, ry, a in puffs:
        fd.ellipse([px - rx, py - ry, px + rx, py + ry], fill=(254, 249, 241, a))
    fl = blur_clean(fl, 22)
    canvas.alpha_composite(fl)

    # Crisp fine flour granules & spilled crumbs on counter
    cr = ImageDraw.Draw(canvas, "RGBA")
    for _ in range(210):
        ang = rng.uniform(0, math.tau)
        rad_x = rng.triangular(35, 470, 160)
        fx = 1024 + math.cos(ang) * rad_x
        fy = 1690 + math.sin(ang) * (rad_x * 0.21) + rng.uniform(-8, 32)
        r = rng.uniform(1.4, 4.6)
        a = rng.randint(105, 220)
        cr.ellipse([fx - r, fy - r * 0.68, fx + r, fy + r * 0.68], fill=(255, 251, 244, a))


def draw_flour_patch(
    target_draw: "ImageDraw.ImageDraw",
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    alpha: int,
    rng: random.Random,
) -> None:
    """Draws an irregular, organic dusty flour smudge (never a single geometric circle)."""
    for _ in range(5):
        ox = cx + rng.uniform(-rx * 0.45, rx * 0.45)
        oy = cy + rng.uniform(-ry * 0.45, ry * 0.45)
        srx = rx * rng.uniform(0.45, 0.85)
        sry = ry * rng.uniform(0.45, 0.85)
        target_draw.ellipse(
            [ox - srx, oy - sry, ox + srx, oy + sry],
            fill=(255, 251, 245, int(alpha * rng.uniform(0.65, 1.0))),
        )


def draw_robot(canvas: "Image.Image") -> None:
    """Renders the tiny earnest kitchen robot with arms raised, chef hat, apron, and flour dust."""
    cx = 1024

    # 1. Raised arms in proud trophy V-pose (right wrist slightly lower under heavy sagging side)
    arms_mask = Image.new("L", (W, H), 0)
    ad = ImageDraw.Draw(arms_mask)
    left_pts = cubic_bezier((828, 1185), (670, 1060), (632, 845), (750, 580), steps=36)
    right_pts = cubic_bezier((1220, 1185), (1382, 1068), (1418, 862), (1325, 646), steps=36)

    for pts in (left_pts, right_pts):
        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            ad.line([p0, p1], fill=255, width=76)
            r = 38
            ad.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], fill=255)
        end = pts[-1]
        ad.ellipse([end[0] - 39, end[1] - 39, end[0] + 39, end[1] + 39], fill=255)

    draw_masked_shading(
        canvas,
        arms_mask,
        base_color=(241, 232, 218),
        highlight_center=(940, 820),
        highlight_radius=620,
        highlight_color=(255, 251, 244),
        shadow_color=(188, 168, 150),
        rim_offset=(9, 7),
        rim_color=(255, 244, 210, 145),
        rim_blur=6,
        edge_ao_color=(150, 116, 92, 80),
    )

    # Teal articulated elbow & shoulder joints
    joint_layer = new_layer((78, 134, 130))
    jd = ImageDraw.Draw(joint_layer)
    for jx, jy, jr in [
        (812, 1180, 44),
        (1236, 1180, 44),
        (672, 902, 42),
        (1378, 916, 42),
    ]:
        jd.ellipse([jx - jr, jy - jr, jx + jr, jy + jr], fill=(78, 134, 130, 255))
        jd.ellipse(
            [jx - jr * 0.65, jy - jr * 0.65, jx + jr * 0.15, jy + jr * 0.15],
            fill=(146, 198, 192, 175),
        )
    canvas.alpha_composite(joint_layer)

    # 2. Stubby legs & rounded feet
    legs_mask = Image.new("L", (W, H), 0)
    ld = ImageDraw.Draw(legs_mask)
    for lx in (cx - 108, cx + 108):
        ld.rounded_rectangle([lx - 42, 1450, lx + 42, 1595], radius=34, fill=255)
        ld.rounded_rectangle([lx - 78, 1555, lx + 78, 1656], radius=46, fill=255)
    draw_masked_shading(
        canvas,
        legs_mask,
        base_color=(232, 222, 208),
        highlight_center=(cx - 120, 1500),
        highlight_radius=320,
        highlight_color=(255, 250, 240),
        shadow_color=(170, 152, 136),
        rim_offset=(7, 6),
        rim_color=(255, 240, 205, 130),
        rim_blur=5,
        edge_ao_color=(130, 98, 76, 75),
    )

    soles = new_layer((65, 118, 115))
    sd = ImageDraw.Draw(soles)
    for lx in (cx - 108, cx + 108):
        sd.rounded_rectangle([lx - 80, 1624, lx + 80, 1660], radius=18, fill=(65, 118, 115, 255))
    canvas.alpha_composite(soles)

    # 3. Torso (plump rounded kitchen-appliance capsule)
    torso_mask = Image.new("L", (W, H), 0)
    td = ImageDraw.Draw(torso_mask)
    td.rounded_rectangle([796, 1122, 1252, 1518], radius=195, fill=255)
    draw_masked_shading(
        canvas,
        torso_mask,
        base_color=(244, 236, 223),
        highlight_center=(925, 1215),
        highlight_radius=340,
        highlight_color=(255, 252, 246),
        shadow_color=(190, 172, 154),
        rim_offset=(12, 9),
        rim_color=(255, 245, 212, 160),
        rim_blur=8,
        edge_ao_color=(150, 116, 92, 85),
    )

    # Teal collar neck ring
    collar = new_layer((76, 132, 128))
    cd = ImageDraw.Draw(collar)
    cd.rounded_rectangle([896, 1086, 1152, 1156], radius=34, fill=(76, 132, 128, 255))
    cd.rounded_rectangle([920, 1094, 1070, 1118], radius=12, fill=(138, 192, 186, 160))
    canvas.alpha_composite(collar)

    # 4. Sage-teal linen apron with pocket & wooden spoon tucked inside
    apron_mask = Image.new("L", (W, H), 0)
    apd = ImageDraw.Draw(apron_mask)
    apron_poly = closed_spline_from_segments(
        [
            ((902, 1175), (975, 1188), (1073, 1188), (1146, 1175)),
            ((1146, 1175), (1162, 1255), (1205, 1315), (1222, 1458)),
            ((1222, 1458), (1120, 1515), (928, 1515), (826, 1458)),
            ((826, 1458), (843, 1315), (886, 1255), (902, 1175)),
        ],
        steps_per_seg=22,
    )
    apd.polygon(apron_poly, fill=255)
    apd.line([(854, 1295), (798, 1325)], fill=255, width=18)
    apd.line([(1194, 1295), (1250, 1325)], fill=255, width=18)
    apd.line([(906, 1182), (925, 1134)], fill=255, width=20)
    apd.line([(1142, 1182), (1123, 1134)], fill=255, width=20)

    draw_masked_shading(
        canvas,
        apron_mask,
        base_color=(86, 142, 138),
        highlight_center=(945, 1280),
        highlight_radius=310,
        highlight_color=(122, 178, 173),
        shadow_color=(48, 88, 86),
        rim_offset=(8, 6),
        rim_color=(220, 245, 238, 120),
        rim_blur=5,
        edge_ao_color=(36, 66, 64, 85),
    )

    # Cream apron pocket, brass bib rivets, and tiny wooden spoon peeking out
    pocket = new_layer((246, 237, 221))
    pkd = ImageDraw.Draw(pocket)
    # Two tiny brass apron rivets
    for rx in (916, 1132):
        pkd.ellipse([rx - 8, 1182, rx + 8, 1198], fill=(224, 172, 98, 255))
    # Wooden spoon peeking up behind the pocket lip
    pkd.line([(1062, 1345), (1096, 1270)], fill=(182, 124, 72, 255), width=16)
    pkd.ellipse([1078, 1244, 1116, 1284], fill=(208, 152, 98, 255))
    pkd.ellipse([1084, 1250, 1106, 1272], fill=(230, 182, 128, 180))
    # Soft pocket drop shadow onto apron
    pkd.rounded_rectangle([944, 1346, 1106, 1456], radius=24, fill=(42, 76, 74, 85))
    # Pocket itself
    pkd.rounded_rectangle([944, 1338, 1104, 1446], radius=24, fill=(246, 237, 221, 255))
    pkd.rounded_rectangle(
        [954, 1348, 1094, 1436],
        radius=18,
        outline=(192, 174, 152, 200),
        width=4,
    )
    canvas.alpha_composite(pocket)

    # 5. Head (large, adorable rounded-dome retro screen head)
    hsh = new_layer((75, 45, 28))
    ImageDraw.Draw(hsh).rounded_rectangle([785, 770, 1263, 1142], radius=165, fill=(75, 45, 28, 65))
    hsh = blur_clean(hsh, 14)
    canvas.alpha_composite(hsh)

    # Side ear-pods & brass-tipped antenna bobble
    ears = new_layer((76, 132, 128))
    ed = ImageDraw.Draw(ears)
    for ex, sign in [(746, -1), (1302, 1)]:
        ed.rounded_rectangle([ex - 30, 895, ex + 30, 995], radius=24, fill=(76, 132, 128, 255))
        ed.ellipse([ex + sign * 8 - 18, 925, ex + sign * 8 + 18, 965], fill=(134, 188, 182, 200))
    ed.line([(1235, 782), (1285, 695)], fill=(96, 146, 142, 255), width=12)
    ed.ellipse([1268, 672, 1308, 712], fill=(246, 172, 92, 255))
    ed.ellipse([1276, 680, 1292, 696], fill=(255, 232, 184, 230))
    canvas.alpha_composite(ears)

    head_mask = Image.new("L", (W, H), 0)
    hd = ImageDraw.Draw(head_mask)
    hd.rounded_rectangle([760, 745, 1288, 1126], radius=175, fill=255)
    draw_masked_shading(
        canvas,
        head_mask,
        base_color=(247, 239, 226),
        highlight_center=(910, 815),
        highlight_radius=370,
        highlight_color=(255, 253, 248),
        shadow_color=(194, 176, 158),
        rim_offset=(12, 10),
        rim_color=(255, 248, 220, 175),
        rim_blur=8,
        edge_ao_color=(148, 114, 90, 95),
    )

    # Dark glossy visor bezel & deep clean face screen (no distracting band across top of eyes)
    bezel = new_layer((42, 52, 64))
    bzd = ImageDraw.Draw(bezel)
    bzd.rounded_rectangle([808, 793, 1240, 1084], radius=134, fill=(64, 80, 90, 255))
    bzd.rounded_rectangle([820, 805, 1228, 1072], radius=124, fill=(24, 30, 42, 255))
    # Subtle glass sheen only along far upper-left corner curve of visor
    bzd.arc([834, 816, 1060, 940], 195, 265, fill=(135, 160, 185, 55), width=10)
    canvas.alpha_composite(bezel)

    # Expressive face: huge earnest eyes, rosy cheek lights, happy little smile
    face = new_layer((255, 232, 184))
    fd = ImageDraw.Draw(face)

    # Rosy glowing cheek lights
    for chx, chy in [(884, 994), (1164, 994)]:
        paste_glow(face, chx, chy, 72, (255, 102, 122), 140, power=1.7)
        fd.ellipse([chx - 32, chy - 20, chx + 32, chy + 20], fill=(255, 130, 146, 235))
        fd.ellipse([chx - 18, chy - 11, chx + 10, chy + 4], fill=(255, 208, 214, 185))

    # Big luminous expressive eyes looking proudly at the viewer
    for ex in (934, 1114):
        ey = 916
        paste_glow(face, ex, ey, 98, (255, 224, 148), 95, power=1.6)
        fd.ellipse([ex - 55, ey - 60, ex + 55, ey + 60], fill=(255, 245, 214, 255))
        fd.ellipse([ex - 45, ey - 49, ex + 45, ey + 49], fill=(255, 251, 236, 255))
        fd.ellipse([ex - 30, ey - 37, ex + 30, ey + 27], fill=(28, 36, 50, 255))
        fd.ellipse([ex - 20, ey - 31, ex + 5, ey - 6], fill=(255, 255, 255, 255))
        fd.ellipse([ex + 9, ey + 2, ex + 23, ey + 16], fill=(255, 252, 236, 235))

    # Cheerful proud LED smile
    paste_glow(face, cx, 1004, 58, (255, 216, 136), 65, power=1.6)
    fd.arc([cx - 46, 972, cx + 46, 1028], 16, 164, fill=(255, 236, 182, 252), width=11)
    fd.ellipse([cx - 46, 995, cx - 35, 1006], fill=(255, 236, 182, 252))
    fd.ellipse([cx + 35, 995, cx + 46, 1006], fill=(255, 236, 182, 252))
    canvas.alpha_composite(face)

    # 6. Jaunty mini chef hat perched slightly tilted on head
    hat_layer = new_layer((252, 248, 240))
    hat_mask = Image.new("L", (W, H), 0)
    hatd = ImageDraw.Draw(hat_mask)
    hatd.ellipse([906, 616, 1028, 728], fill=255)
    hatd.ellipse([962, 594, 1086, 718], fill=255)
    hatd.ellipse([1018, 620, 1136, 730], fill=255)
    hatd.rounded_rectangle([928, 694, 1114, 764], radius=22, fill=255)
    draw_masked_shading(
        hat_layer,
        hat_mask,
        base_color=(252, 248, 240),
        highlight_center=(982, 636),
        highlight_radius=170,
        highlight_color=(255, 255, 255),
        shadow_color=(204, 192, 178),
        rim_offset=(6, 5),
        rim_color=(255, 252, 240, 180),
        rim_blur=4,
        edge_ao_color=(166, 138, 116, 80),
    )
    hpd = ImageDraw.Draw(hat_layer)
    hpd.line([(972, 650), (968, 706)], fill=(210, 196, 180, 165), width=5)
    hpd.line([(1022, 634), (1022, 704)], fill=(210, 196, 180, 165), width=5)
    hpd.line([(1072, 652), (1076, 706)], fill=(210, 196, 180, 165), width=5)
    hpd.arc([926, 722, 1116, 768], 8, 172, fill=(198, 184, 168, 190), width=6)
    hat_layer = hat_layer.rotate(6.5, resample=Image.Resampling.BICUBIC, center=(1024, 730))
    canvas.alpha_composite(hat_layer)

    # 7. Authentic chalky flour smudges + speckles on head, hat, arms, and apron (halo-free!)
    flour_smudge = new_layer((255, 251, 245))
    fsd = ImageDraw.Draw(flour_smudge)
    rng = random.Random(77)

    # Organic powdery smudges on chef hat, head, forearms, and apron
    patch_specs = [
        (955, 655, 28, 18, 125),
        (845, 795, 34, 20, 115),
        (1196, 812, 28, 16, 105),
        (686, 855, 30, 22, 115),
        (1378, 902, 28, 20, 115),
        (912, 1268, 46, 30, 130),
        (1088, 1312, 38, 24, 120),
        (995, 1418, 52, 28, 120),
    ]
    for sx, sy, rx, ry, a in patch_specs:
        draw_flour_patch(fsd, sx, sy, rx, ry, a, rng)

    # Cute little dusty flour handprint smudge on left side of apron!
    hx, hy = 918, 1280
    fsd.ellipse([hx - 20, hy - 16, hx + 20, hy + 20], fill=(255, 251, 245, 145))
    for fx, fy in [(-18, -26), (-4, -32), (12, -28), (24, -14)]:
        fsd.ellipse([hx + fx - 7, hy + fy - 11, hx + fx + 7, hy + fy + 11], fill=(255, 251, 245, 140))

    flour_smudge = blur_clean(flour_smudge, 7.5)
    canvas.alpha_composite(flour_smudge)

    # Crisp fine flour dust speckles (unblurred so they look like real dry flour grains)
    specks = ImageDraw.Draw(canvas, "RGBA")
    for sx, sy, rx, ry, _ in patch_specs:
        for _ in range(22):
            ang = rng.uniform(0, math.tau)
            dist = rng.uniform(0.0, 1.4)
            px = sx + math.cos(ang) * rx * dist
            py = sy + math.sin(ang) * ry * dist
            r = rng.uniform(1.6, 4.4)
            specks.ellipse(
                [px - r, py - r, px + r, py + r],
                fill=(255, 252, 246, rng.randint(145, 235)),
            )


def draw_lopsided_loaf(canvas: "Image.Image") -> None:
    """Renders the giant, hilariously lopsided sourdough loaf held overhead + gripping claws."""
    # Cast shadow from the loaf onto the robot's chef hat & top head
    lsh = new_layer((78, 44, 24))
    ImageDraw.Draw(lsh).ellipse([835, 560, 1235, 682], fill=(78, 44, 24, 92))
    lsh = blur_clean(lsh, 22)
    canvas.alpha_composite(lsh)

    # Comically extreme lopsided sourdough silhouette:
    # Left half: ballooned up high into a proud puffed oven-spring dome
    # Right half: collapsed, squished, and sagging dramatically downward past the right hand!
    loaf_segments = [
        # Left underside resting in left hand -> sweeping out and up into puffed dome
        ((694, 566), (560, 558), (532, 336), (656, 238)),
        # Top of giant ballooned left dome -> dips sharply across narrow waist
        ((656, 238), (776, 146), (998, 162), (1092, 302)),
        # Deflated, slumped right shoulder sloping down
        ((1092, 302), (1216, 355), (1465, 378), (1504, 535)),
        # Heavy melted overhang sagging well below the right hand!
        ((1504, 535), (1522, 658), (1395, 706), (1292, 636)),
        # Sagging underside curving across middle back to left hand
        ((1292, 636), (1142, 588), (885, 564), (694, 566)),
    ]
    loaf_poly = closed_spline_from_segments(loaf_segments, steps_per_seg=34)

    loaf_mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(loaf_mask).polygon(loaf_poly, fill=255)

    # Warm golden-amber crust base shading
    draw_masked_shading(
        canvas,
        loaf_mask,
        base_color=(216, 136, 58),
        highlight_center=(812, 286),
        highlight_radius=460,
        highlight_color=(248, 192, 108),
        shadow_color=(132, 68, 26),
        rim_offset=(14, 10),
        rim_color=(255, 238, 182, 195),
        rim_blur=9,
        edge_ao_color=(104, 48, 18, 95),
    )

    # Rich caramelized mahogany baking gradients & slump creases inside mask
    crust_tex = new_layer((176, 92, 36))
    ctd = ImageDraw.Draw(crust_tex)
    # Toasted upper dome & slight caramelization on sagging shoulder
    ctd.ellipse([595, 172, 1055, 385], fill=(168, 82, 28, 110))
    ctd.ellipse([1165, 358, 1485, 515], fill=(176, 92, 34, 85))
    # Pinch & sag fold lines where the loaf collapsed on the right
    ctd.arc([1055, 295, 1345, 510], 200, 325, fill=(108, 48, 16, 155), width=14)
    ctd.arc([1235, 445, 1485, 635], 188, 318, fill=(116, 54, 18, 140), width=12)
    ctd.arc([1320, 520, 1500, 680], 175, 290, fill=(110, 50, 18, 120), width=10)

    # Subtle artisanal crust crackle / micro-blisters (warm subtle variation, not polka dots)
    rng = random.Random(2026)
    for _ in range(75):
        bx = rng.uniform(595, 1455)
        by = rng.uniform(210, 615)
        br = rng.uniform(3.0, 8.5)
        col = (
            (138, 68, 24, rng.randint(42, 82))
            if rng.random() < 0.55
            else (248, 204, 134, rng.randint(42, 80))
        )
        ctd.ellipse([bx - br, by - br * 0.65, bx + br, by + br * 0.65], fill=col)

    crust_tex = blur_clean(crust_tex, 3.0)

    # Scoring slashes + iconic lifted sourdough "ear" + rustic wheat nicks
    slash_layer = new_layer((232, 186, 112))
    sd = ImageDraw.Draw(slash_layer)

    # Main burst leaf slash on the ballooned left dome (curved diagonal, not horizontal eye-shape)
    main_slash = closed_spline_from_segments(
        [
            ((668, 338), (748, 246), (885, 224), (998, 296)),
            ((998, 296), (924, 354), (776, 382), (668, 338)),
        ],
        steps_per_seg=26,
    )
    sd.polygon(main_slash, fill=(246, 214, 148, 245))
    # Baked crumb shadow and pore speckles inside the open score
    sd.polygon(
        [(702, 334), (778, 286), (892, 274), (964, 302), (894, 344), (778, 358)],
        fill=(228, 178, 102, 215),
    )
    for _ in range(38):
        px = rng.uniform(710, 950)
        py = rng.uniform(284, 348)
        pr = rng.uniform(2.0, 5.2)
        sd.ellipse([px - pr, py - pr * 0.8, px + pr, py + pr * 0.8], fill=(196, 138, 66, 125))
    # Crispy dark-caramelized curled sourdough "ear" ridge along the upper cut
    ear_pts = cubic_bezier((664, 338), (754, 226), (896, 210), (1004, 296), steps=30)
    for i in range(len(ear_pts) - 1):
        sd.line([ear_pts[i], ear_pts[i + 1]], fill=(128, 56, 16, 242), width=16)

    # Rustic small side wheat-leaf nicks on left shoulder for unmistakable sourdough character
    for nx0, ny0, nx1, ny1 in [(608, 396, 654, 372), (632, 438, 684, 416)]:
        sd.line([(nx0, ny0), (nx1, ny1)], fill=(244, 206, 138, 225), width=11)
        sd.line([(nx0, ny0 - 5), (nx1, ny1 - 5)], fill=(142, 68, 24, 210), width=5)

    # Squished, warped secondary slash on the sagging right lobe
    sag_slash = closed_spline_from_segments(
        [
            ((1148, 432), (1228, 422), (1325, 456), (1382, 514)),
            ((1382, 514), (1314, 518), (1214, 482), (1148, 432)),
        ],
        steps_per_seg=22,
    )
    sd.polygon(sag_slash, fill=(240, 200, 132, 230))
    sd.line([(1148, 432), (1260, 436), (1380, 512)], fill=(138, 64, 20, 225), width=10)

    # Chalky white artisan flour dusting across top crust & crevices (halo-free!)
    loaf_flour = new_layer((255, 250, 242))
    lfd = ImageDraw.Draw(loaf_flour)
    for fx, fy, rx, ry, a in [
        (782, 220, 118, 42, 135),
        (932, 254, 88, 36, 115),
        (676, 398, 70, 38, 105),
        (1248, 408, 86, 34, 115),
        (1386, 476, 62, 30, 95),
    ]:
        draw_flour_patch(lfd, fx, fy, rx, ry, a, rng)
    loaf_flour = blur_clean(loaf_flour, 13)

    # Composite crust details strictly clipped inside loaf_mask
    combined_detail = Image.alpha_composite(crust_tex, slash_layer)
    combined_detail = Image.alpha_composite(combined_detail, loaf_flour)
    detail_alpha = ImageChops.multiply(combined_detail.getchannel("A"), loaf_mask)
    combined_detail.putalpha(detail_alpha)
    canvas.alpha_composite(combined_detail)

    # Rogue falling crumbs dropping off the heavy sagging right overhang!
    crumb = new_layer((214, 142, 64))
    cbd = ImageDraw.Draw(crumb)
    cbd.polygon([(1435, 708), (1452, 700), (1458, 720), (1438, 724)], fill=(214, 142, 64, 240))
    cbd.ellipse([1414, 758, 1428, 772], fill=(228, 164, 86, 220))
    cbd.ellipse([1446, 796, 1455, 805], fill=(238, 184, 108, 195))
    canvas.alpha_composite(crumb)

    # Soft shadow cast by sagging bread onto the right wrist/hand
    hsh = new_layer((86, 46, 22))
    ImageDraw.Draw(hsh).ellipse([1276, 582, 1384, 652], fill=(86, 46, 22, 95))
    hsh = blur_clean(hsh, 8)
    canvas.alpha_composite(hsh)

    # 8. Cute padded robot hands/claws gripping the bottom of the loaf
    hands_mask = Image.new("L", (W, H), 0)
    hnd = ImageDraw.Draw(hands_mask)
    # Left hand supporting high left bottom
    hnd.ellipse([704, 526, 796, 598], fill=255)
    hnd.rounded_rectangle([718, 502, 756, 565], radius=18, fill=255)
    hnd.rounded_rectangle([752, 506, 788, 566], radius=18, fill=255)
    # Right hand bracing lower under heavy sagging right bottom
    hnd.ellipse([1278, 592, 1372, 666], fill=255)
    hnd.rounded_rectangle([1292, 570, 1330, 634], radius=18, fill=255)
    hnd.rounded_rectangle([1328, 576, 1364, 638], radius=18, fill=255)

    draw_masked_shading(
        canvas,
        hands_mask,
        base_color=(82, 138, 134),
        highlight_center=(850, 535),
        highlight_radius=550,
        highlight_color=(138, 194, 188),
        shadow_color=(44, 82, 78),
        rim_offset=(6, 5),
        rim_color=(230, 250, 245, 135),
        rim_blur=4,
        edge_ao_color=(32, 62, 58, 95),
    )


def draw_ambient_flour_motes(canvas: "Image.Image") -> None:
    """Adds subtle floating flour motes catching the warm morning sunbeam (halo-free)."""
    motes = new_layer((255, 250, 238))
    md = ImageDraw.Draw(motes)
    rng = random.Random(314)
    for _ in range(55):
        mx = rng.uniform(240, 1620)
        my = rng.uniform(200, 1440)
        r = rng.uniform(2.0, 5.0)
        a = rng.randint(55, 135)
        md.ellipse([mx - r, my - r, mx + r, my + r], fill=(255, 250, 238, a))
    motes = blur_clean(motes, 1.5)
    canvas.alpha_composite(motes)


def add_soft_vignette(canvas: "Image.Image") -> None:
    """Applies an ultra-gentle corner warmth without any artificial spotlight ring."""
    vig = make_radial_glow(
        W,
        (78, 42, 22, 0),
        (78, 42, 22, 40),
        power=3.2,
    )
    canvas.alpha_composite(vig)


def render_pil(out_path: Path) -> None:
    canvas = Image.new("RGBA", (W, H), (254, 237, 212, 255))
    build_background(canvas)
    draw_counter_shadows_and_flour(canvas)
    draw_robot(canvas)
    draw_lopsided_loaf(canvas)
    draw_ambient_flour_motes(canvas)
    add_soft_vignette(canvas)

    final_img = canvas.resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.Resampling.LANCZOS).convert("RGB")
    final_img = ImageEnhance.Contrast(final_img).enhance(1.03)
    final_img.save(out_path, format="PNG", optimize=True)


def render_stdlib_fallback(out_path: Path) -> None:
    """Pure-stdlib 1024x1024 RGB PNG fallback when Pillow is unavailable."""
    w, h = OUTPUT_SIZE, OUTPUT_SIZE
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            t = y / (h - 1)
            if y > 760:
                r, g, b = 184, 128, 80
            else:
                r = int(lerp(255, 230, t))
                g = int(lerp(240, 188, t))
                b = int(lerp(218, 146, t))
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    out_path.write_bytes(png)


def main() -> None:
    out_path = Path(__file__).resolve().parent / "entry.png"
    if HAS_PIL:
        render_pil(out_path)
    else:
        render_stdlib_fallback(out_path)
    size_bytes = out_path.stat().st_size
    print(f"Rendered {out_path} ({OUTPUT_SIZE}x{OUTPUT_SIZE}, {size_bytes} bytes, PIL={HAS_PIL})")


if __name__ == "__main__":
    main()
