import math
import numpy as np
import matplotlib.pyplot as plt

def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def hue_delta_deg(a: float, b: float) -> float:
    return ((b - a + 540.0) % 360.0) - 180.0

def hue_lerp_shortest(h0: float, h1: float, u: float) -> float:
    a = h0 % 360.0
    b = h1 % 360.0
    d = hue_delta_deg(a, b)
    return (a + d * u) % 360.0

def hue_cos_window(h: float, center: float, halfwidth: float) -> float:
    d = abs(hue_delta_deg(center, h))
    if d >= halfwidth:
        return 0.0
    x = d / halfwidth
    return 0.5 * (1.0 + math.cos(math.pi * x))

def bump_mid(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * (1.0 - t)

def get_chroma_multiplier(cls: str, h_deg: float) -> float:
    h = h_deg % 360.0
    if cls == "people":
        return 1.22 if (330 <= h or h <= 35) else 1.10
    if cls == "vehicles":
        return 0.88
    if cls == "traffic_signs":
        return 0.76
    return 1.0

def get_lightness_bias(cls: str, h_deg: float) -> float:
    h = h_deg % 360.0
    if cls == "traffic_signs":
        return -0.03 * hue_cos_window(h, center=95.0, halfwidth=40.0)
    if cls == "vehicles":
        return +0.02 * hue_cos_window(h, center=250.0, halfwidth=60.0)
    if cls == "people":
        return -0.01 * hue_cos_window(h, center=0.0, halfwidth=45.0)
    return 0.0

# OKLab matrices (Björn Ottosson)
M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

def srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

def linear_to_srgb(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1 / 2.4)) - 0.055

def srgb_to_oklch(r: float, g: float, b: float):
    rl, gl, bl = srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)
    lms = M1 @ np.array([rl, gl, bl], dtype=np.float64)
    l_, m_, s_ = np.cbrt(lms)
    Lab = M2 @ np.array([l_, m_, s_], dtype=np.float64)
    L, a, bb = float(Lab[0]), float(Lab[1]), float(Lab[2])
    C = float(math.hypot(a, bb))
    h = float(math.degrees(math.atan2(bb, a)) % 360.0) if C > 1e-12 else 0.0
    return L, C, h

def oklch_to_linear_srgb(L: float, C: float, h_deg: float):
    h = math.radians(h_deg % 360.0)
    a = C * math.cos(h)
    b = C * math.sin(h)

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l, m, s = l_**3, m_**3, s_**3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return float(r), float(g), float(bb)

def in_gamut(rgb_lin):
    r, g, b = rgb_lin
    return (0.0 <= r <= 1.0) and (0.0 <= g <= 1.0) and (0.0 <= b <= 1.0)

def gamut_map_chroma(L: float, C: float, h_deg: float, iters: int = 24):
    if in_gamut(oklch_to_linear_srgb(L, C, h_deg)):
        return C, False
    lo, hi = 0.0, max(0.0, C)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if in_gamut(oklch_to_linear_srgb(L, mid, h_deg)):
            lo = mid
        else:
            hi = mid
    return lo, True

def oklch_to_rgb01(L: float, C: float, h_deg: float):
    C_use, mapped = gamut_map_chroma(L, C, h_deg)
    r_lin, g_lin, b_lin = oklch_to_linear_srgb(L, C_use, h_deg)
    r = linear_to_srgb(max(0.0, min(1.0, r_lin)))
    g = linear_to_srgb(max(0.0, min(1.0, g_lin)))
    b = linear_to_srgb(max(0.0, min(1.0, b_lin)))
    return (r, g, b), mapped

def quadratic_interp(t: float, y0: float, y_mid: float, y1: float) -> float:
    return (2*t*t - 3*t + 1)*y0 + (-4*t*t + 4*t)*y_mid + (2*t*t - t)*y1

def quadratic_hue(t: float, h0: float, hm: float, h1: float) -> float:
    d0m = hue_delta_deg(h0, hm)
    dm1 = hue_delta_deg(hm, h1)
    total_delta = d0m + dm1
    delta = quadratic_interp(t, 0.0, d0m, total_delta)
    return (h0 + delta) % 360.0

ANCHORS_RGB = {
    "vehicles":      ((110, 130, 230), (108, 0, 204)),
    "people":        ((224, 80, 150),  (204, 68, 0)),
    "traffic_signs": ((214, 173, 91),  (190, 190, 0)),
}

MID_ANCHORS_OKLCH = {
    "people":        (0.62795536, 0.25768331, 29.233885),
    "vehicles":      (0.55,       0.20,       260.0),
    "traffic_signs": (0.80,       0.16,        95.0),
}

RULES = {
    "vehicles":      dict(L_min=0.0, L_max=1.0, C_min=0.0, C_max=0.50, kC_mid_boost=0.04, L_mid_boost=0.0),
    "people":        dict(L_min=0.0, L_max=1.0, C_min=0.0, C_max=0.55, kC_mid_boost=0.18, L_mid_boost=0.0),
    "traffic_signs": dict(L_min=0.0, L_max=1.0, C_min=0.0, C_max=0.45, kC_mid_boost=0.06, L_mid_boost=0.0),
}

def build_raw_anchors_3():
    out = {}
    for cls, (low, high) in ANCHORS_RGB.items():
        L0, C0, H0 = srgb_to_oklch(low[0]/255.0, low[1]/255.0, low[2]/255.0)
        L1, C1, H1 = srgb_to_oklch(high[0]/255.0, high[1]/255.0, high[2]/255.0)

        k0 = get_chroma_multiplier(cls, H0)
        b0 = get_lightness_bias(cls, H0)
        k1 = get_chroma_multiplier(cls, H1)
        b1 = get_lightness_bias(cls, H1)

        L0_raw = L0 - b0
        C0_raw = C0 / max(1e-12, k0)
        L1_raw = L1 - b1
        C1_raw = C1 / max(1e-12, k1)

        Lm_tgt, Cm_tgt, Hm = MID_ANCHORS_OKLCH[cls]
        r = RULES[cls]
        bm = 1.0
        k = get_chroma_multiplier(cls, Hm)
        b = get_lightness_bias(cls, Hm)

        Lm_raw = Lm_tgt - b - (r["L_mid_boost"] * bm)
        Cm_raw = Cm_tgt / max(1e-12, (k * (1.0 + r["kC_mid_boost"] * bm)))

        out[cls] = dict(
            L=(L0_raw, Lm_raw, L1_raw),
            C=(C0_raw, Cm_raw, C1_raw),
            H=(H0, Hm, H1),
        )
    return out

RAW_ANCH = build_raw_anchors_3()

def oklch_pre_map(cls: str, t: float, method: str = "v3", gamma: float = 1.0):
    t = clamp01((t ** gamma) if gamma != 1.0 else t)
    anc = RAW_ANCH[cls]
    L0, Lm, L1 = anc["L"]
    C0, Cm, C1 = anc["C"]
    H0, Hm, H1 = anc["H"]

    if method == "v2":
        if t <= 0.5:
            u = t / 0.5
            L = lerp(L0, Lm, u)
            C = lerp(C0, Cm, u)
            H = hue_lerp_shortest(H0, Hm, u)
        else:
            u = (t - 0.5) / 0.5
            L = lerp(Lm, L1, u)
            C = lerp(Cm, C1, u)
            H = hue_lerp_shortest(Hm, H1, u)
    else:
        L = quadratic_interp(t, L0, Lm, L1)
        C = quadratic_interp(t, C0, Cm, C1)
        H = quadratic_hue(t, H0, Hm, H1)

    r = RULES[cls]
    bm = bump_mid(t)
    k = get_chroma_multiplier(cls, H)
    b = get_lightness_bias(cls, H)

    C2 = C * k * (1.0 + r["kC_mid_boost"] * bm)
    L2 = L + b + r["L_mid_boost"] * bm

    L2 = max(r["L_min"], min(r["L_max"], L2))
    C2 = max(r["C_min"], min(r["C_max"], C2))
    return L2, C2, H

def oklch_post_map(cls: str, t: float, method: str = "v3", gamma: float = 1.0):
    L2, C2, H = oklch_pre_map(cls, t, method=method, gamma=gamma)
    (r, g, b), _ = oklch_to_rgb01(L2, C2, H)
    return srgb_to_oklch(r, g, b)

def oklch_to_cart(L: float, C: float, H: float):
    hr = math.radians(H % 360.0)
    x = C * math.cos(hr)
    y = C * math.sin(hr)
    z = L
    return x, y, z

def plot_paths(method: str = "v3", postmap: bool = False, n: int = 101, out: str = "oklch_paths_3d.png"):
    ts = np.linspace(0.0, 1.0, n)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("a = C cos(H)")
    ax.set_ylabel("b = C sin(H)")
    ax.set_zlabel("L")

    for cls in ["vehicles", "people", "traffic_signs"]:
        xs, ys, zs = [], [], []
        for t in ts:
            if postmap:
                L, C, H = oklch_post_map(cls, float(t), method=method)
            else:
                L, C, H = oklch_pre_map(cls, float(t), method=method)
            x, y, z = oklch_to_cart(L, C, H)
            xs.append(x); ys.append(y); zs.append(z)
        ax.plot(xs, ys, zs, label=f"{cls} ({method})")

        for ta in [0.0, 0.5, 1.0]:
            if postmap:
                La, Ca, Ha = oklch_post_map(cls, ta, method=method)
            else:
                La, Ca, Ha = oklch_pre_map(cls, ta, method=method)
            xa, ya, za = oklch_to_cart(La, Ca, Ha)
            ax.scatter([xa], [ya], [za])

    ax.legend()
    ax.set_title(f"OKLCH 3D Paths ({method}) - {'post-gamut-map' if postmap else 'pre-gamut-map'}")
    plt.tight_layout()
    fig.savefig(out, dpi=220)
    plt.show()

if __name__ == "__main__":
    # Examples:
    #   python oklch_path_3d.py
    #   python oklch_path_3d.py  (then edit method/postmap in plot_paths call below)
    plot_paths(method="v3", postmap=False, out="oklch_paths_3d_v3_pre.png")
