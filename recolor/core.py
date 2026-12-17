"""Recolor core: OKLab/OKLCH math, recolor rules, palette analysis, recipe I/O.

Design
------
* All color math runs on the *unique colors* of an image, not on every pixel.
  Flat / cel-shaded art has few unique colors, so an 8K sprite sheet recolors
  in milliseconds after a one-time np.unique pass (ImageData).
* A rule = (source color, target color, tolerance...). Masks are computed from
  the ORIGINAL colors for every rule, so rules don't chain into each other.
* Lightness is remapped piecewise so black stays black and white stays white:
      darker than source  -> scaled toward target L  (outline blends keep working)
      lighter than source -> interpolated toward 1.0 (highlight / bg blends)
  Chroma is scaled by target/source ratio, hue offset from source is kept.
  This is what makes yellow -> WHITE work (a plain hue shift never can).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# Color space conversion (Björn Ottosson's OKLab). Inputs: float32 (..., 3)
# --------------------------------------------------------------------------

def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)
_M2_INV = np.linalg.inv(_M2)
_M1_INV = np.linalg.inv(_M1)


def rgb_to_oklab(rgb01):
    lms = srgb_to_linear(rgb01) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_rgb(lab):
    lms = (lab @ _M2_INV.T) ** 3
    return linear_to_srgb(lms @ _M1_INV.T)


def oklab_to_lch(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return np.stack([L, np.hypot(a, b), np.arctan2(b, a)], axis=-1)  # H in radians


def lch_to_oklab(lch):
    L, C, H = lch[..., 0], lch[..., 1], lch[..., 2]
    return np.stack([L, C * np.cos(H), C * np.sin(H)], axis=-1)


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.strip().lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*[int(round(v)) for v in rgb])


def color_lch(hex_color: str) -> np.ndarray:
    rgb = np.array(hex_to_rgb(hex_color), dtype=np.float64) / 255.0
    return oklab_to_lch(rgb_to_oklab(rgb))


# --------------------------------------------------------------------------
# Rules & recipes
# --------------------------------------------------------------------------

NEUTRAL_C = 0.035  # below this chroma a source color is treated as gray/white/black


@dataclass
class Rule:
    source: str = "#F8E888"      # color picked from the image
    target: str = "#D93030"      # color to turn it into
    tolerance: float = 25.0      # hue tolerance in degrees (or distance*100 for neutral sources)
    feather: float = 15.0        # soft falloff beyond tolerance, same unit
    strength: float = 1.0        # 0..1 mix with original
    chroma_limit: float = 200.0  # % above source saturation still selected (200 = off)
    mode: str = "hue"            # "hue": soft hue selection | "palette": exact palette swap w/ AA blends
    enabled: bool = True
    name: str = ""

    @staticmethod
    def from_dict(d: dict) -> "Rule":
        known = {k: d[k] for k in Rule.__dataclass_fields__ if k in d}
        return Rule(**known)


@dataclass
class Recipe:
    rules: list[Rule] = field(default_factory=list)
    name: str = "variant"
    source_image: str = ""

    def to_json(self) -> str:
        return json.dumps({"name": self.name, "source_image": self.source_image,
                           "rules": [asdict(r) for r in self.rules]},
                          indent=2, ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> "Recipe":
        d = json.loads(text)
        return Recipe(rules=[Rule.from_dict(r) for r in d.get("rules", [])],
                      name=d.get("name", "variant"),
                      source_image=d.get("source_image", ""))

    def save(self, path: str | Path):
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Recipe":
        return Recipe.from_json(Path(path).read_text(encoding="utf-8"))


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def rule_mask(lch: np.ndarray, rule: Rule) -> np.ndarray:
    """Soft 0..1 selection of colors that belong to rule.source."""
    s = color_lch(rule.source)
    L, C, H = lch[:, 0], lch[:, 1], lch[:, 2]
    tol, fea = max(rule.tolerance, 0.0), max(rule.feather, 1e-3)

    if s[1] < NEUTRAL_C:
        # Neutral source (white / gray / black): plain OKLab distance.
        lab = lch_to_oklab(lch)
        d = np.linalg.norm(lab - lch_to_oklab(s[None]), axis=1) * 100.0
        return 1.0 - _smooth((d - tol) / fea)

    # Chromatic source: select by hue, weighted by how much chroma is present.
    # Anti-aliased blends (yellow->black outline, yellow->white bg) keep the
    # source hue with reduced chroma, so they get a partial mask and blend in.
    dh = np.degrees(np.abs(np.angle(np.exp(1j * (H - s[2])))))
    m_hue = 1.0 - _smooth((dh - tol) / fea)
    m_chroma = _smooth((C / s[1] - 0.08) / 0.35)
    m = m_hue * m_chroma
    if rule.chroma_limit < 200:
        # Exclude colors MORE saturated than the source (e.g. orange eyes on a
        # yellow body). Less saturated = anti-aliasing / highlights, keep those.
        over = (C / s[1] - 1.0) * 100.0
        m = m * (1.0 - _smooth((over - rule.chroma_limit) / 8.0))
    return m


def recolor_lch(lch: np.ndarray, rule: Rule) -> np.ndarray:
    """Relative recolor of every color as if it were a variant of rule.source."""
    s, t = color_lch(rule.source), color_lch(rule.target)
    L, C, H = lch[:, 0], lch[:, 1], lch[:, 2]

    # Lightness: darker side scales toward black (outline blends stay correct);
    # lighter side moves toward white but never steeper than 1:1, otherwise tiny
    # compression noise above the source L gets amplified into speckles.
    sL, tL = s[0], t[0]
    k_up = min((1 - tL) / max(1 - sL, 1e-4), 1.0)
    newL = np.where(L <= sL,
                    L * (tL / max(sL, 1e-4)),
                    tL + (L - sL) * k_up)

    if s[1] < NEUTRAL_C:
        # Neutral source has no meaningful hue: take target hue/chroma directly,
        # scaled by how bright the pixel is relative to the source.
        newC = np.full_like(C, t[1])
        newH = np.full_like(H, t[2])
    else:
        newC = C * (t[1] / s[1])
        newH = t[2] + (H - s[2])  # keep shading hue shifts (e.g. orange shadows)
    return np.stack([np.clip(newL, 0, 1), np.maximum(newC, 0), newH], axis=1)


PALETTE_MERGE = 0.07  # sRGB distance: base-palette anchors this close to a rule source are dropped


def palette_map(rgb: np.ndarray, rules: list[Rule], base_palette: list[str], details: bool = False,
                exclude=None, forbid=None):
    """Palette swap that understands anti-aliasing.

    Cel art pixels are (almost) always a blend of two flat colors: fill<->outline,
    eye<->outline, fill<->background. Every unique color is projected onto the
    nearest segment between two anchor colors (image palette + rule sources +
    black/white), giving the pair (i, j) and blend t. The result is the same blend
    of the *mapped* anchors, plus the small residual (texture/noise) on top.
    Non-rule anchors map to themselves, so untouched colors come back exact.

    exclude: rule index or list of them; only blends involving some other rule are
    considered (used to re-home stray pixels onto the main fill).
    """
    excl = set() if exclude is None else ({exclude} if isinstance(exclude, int) else set(exclude))
    forbid = forbid or set()   # rule pairs (i, j), i < j, that never touch in the image
    srcs = [np.array(hex_to_rgb(r.source)) / 255.0 for r in rules]
    anchors = list(srcs)
    src_lch = [oklab_to_lch(rgb_to_oklab(s)) for s in srcs]

    def same_family(a):
        """Shade of a rule source (dithered/lighter/darker variant): must NOT stay untouched."""
        al = oklab_to_lch(rgb_to_oklab(a))
        for s, sl in zip(srcs, src_lch):
            dist = np.linalg.norm(a - s)
            if dist <= PALETTE_MERGE:
                return True
            dh = np.degrees(abs(np.angle(np.exp(1j * (al[2] - sl[2])))))
            if dist < 0.2 and al[1] > 0.04 and sl[1] > 0.04 and dh < 15:
                return True
        return False

    cand = [np.array(hex_to_rgb(hx)) / 255.0 for hx in base_palette + ["#000000", "#FFFFFF"]]

    def is_blend_of_source(a):
        """k-means also picks up anti-aliasing midpoints (e.g. yellow halfway to the
        black outline). Those are not real colors: if one stayed an untouched anchor,
        a gold/brown line would survive inside every outline."""
        for s in srcs:
            for o in cand + srcs:
                ab = o - s
                den = float(ab @ ab)
                if den < 1e-6:
                    continue
                t = float((a - s) @ ab) / den
                if 0.1 < t < 0.9 and np.linalg.norm(a - (s + t * ab)) < 0.05:
                    return True
        return False

    for a in cand:
        # neutral colors (outline grays, white fur) are real colors: never dropped as blends
        chromatic = oklab_to_lch(rgb_to_oklab(a))[1] > 0.03
        if same_family(a) or (chromatic and is_blend_of_source(a)):
            continue
        if all(np.linalg.norm(a - b) > 1e-3 for b in anchors):
            anchors.append(a)
    A = np.array(anchors)                      # (K,3)
    palette_map.last_anchors = A               # for inspection / debugging
    M = A.copy()
    for i, r in enumerate(rules):
        tgt = np.array(hex_to_rgb(r.target)) / 255.0
        s = float(np.clip(r.strength, 0, 1))
        M[i] = A[i] * (1 - s) + tgt * s

    n_rule = len(rules)
    best_d = np.full(len(rgb), np.inf)
    out = rgb.copy()
    q_best = rgb.copy()
    mapped = np.zeros(len(rgb), dtype=bool)
    label = np.full(len(rgb), -1)        # which rule owns the color (-1: none)
    share = np.zeros(len(rgb))           # how much of that rule's source is in the blend
    for i, j in zip(*np.triu_indices(len(A))):   # includes i == j (pure anchor)
        if excl and (i in excl or j in excl or (i >= n_rule and j >= n_rule)):
            continue
        if (i, j) in forbid:
            continue
        a, ab = A[i], A[j] - A[i]
        den = float(ab @ ab)
        t = np.zeros(len(rgb)) if den < 1e-12 else np.clip(((rgb - a) @ ab) / den, 0, 1)
        q = a + t[:, None] * ab
        d = np.linalg.norm(rgb - q, axis=1)
        better = d < best_d
        best_d[better] = d[better]
        if i < n_rule or j < n_rule:
            out[better] = M[i] + t[better, None] * (M[j] - M[i])
            q_best[better] = q[better]
            mapped[better] = True
            tb = t[better]
            if i < n_rule:
                li, si = np.full(len(tb), i), 1 - tb
            else:
                li, si = np.full(len(tb), -1), np.zeros(len(tb))
            if j < n_rule:
                use_j = (li < 0) | (tb > 0.5)
                li = np.where(use_j, j, li)
                si = np.where(use_j, tb, si)
            label[better], share[better] = li, si
        else:
            out[better] = rgb[better]   # blend of untouched colors: leave exactly as is
            mapped[better] = False
            label[better], share[better] = -1, 0
    # Residual (what the blend model doesn't explain: texture, compression noise)
    # is carried over as LIGHTNESS only. Carrying it in RGB would also carry its
    # hue: a slightly over-saturated yellow pixel would leave a yellow tint on the
    # new color.
    if mapped.any():
        dL = rgb_to_oklab(rgb[mapped])[:, 0] - rgb_to_oklab(q_best[mapped])[:, 0]
        lab = rgb_to_oklab(np.clip(out[mapped], 0, 1))
        lab[:, 0] += dL
        out[mapped] = oklab_to_rgb(lab)
    out = np.clip(out, 0, 1)
    return (out, label, share, best_d) if details else out


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary square dilation with separable max (fast on 8K images)."""
    out = mask.copy()
    for axis in (0, 1):
        src = out.copy()
        for k in range(1, r + 1):
            if axis == 0:
                out[k:] |= src[:-k]
                out[:-k] |= src[k:]
            else:
                out[:, k:] |= src[:, :-k]
                out[:, :-k] |= src[:, k:]
    return out


def apply_rules(rgb_u8: np.ndarray, rules: list[Rule], base_palette: list[str] | None = None,
                forbid=None) -> np.ndarray:
    """rgb_u8: (N,3) uint8 unique colors -> recolored (N,3) uint8."""
    rgb = rgb_u8.astype(np.float64) / 255.0
    lab = rgb_to_oklab(rgb)
    lch = oklab_to_lch(lab)
    pal_rules = [r for r in rules if r.enabled and r.mode == "palette"]
    if pal_rules:
        out = rgb_to_oklab(palette_map(rgb, pal_rules, base_palette or [], forbid=forbid))
    else:
        out = lab.copy()
    for r in rules:
        if not r.enabled or r.mode == "palette":
            continue
        m = rule_mask(lch, r) * float(np.clip(r.strength, 0, 1))
        sel = m > 1e-4
        if not sel.any():
            continue
        new_lab = lch_to_oklab(recolor_lch(lch[sel], r))
        out[sel] = out[sel] * (1 - m[sel, None]) + new_lab * m[sel, None]
    res = oklab_to_rgb(out)
    return np.clip(np.round(res * 255.0), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Image container: unique colors + inverse index (the speed trick)
# --------------------------------------------------------------------------

class ImageData:
    SPECK_PX = 12   # smaller clusters of a foreign rule's color inside a region = noise

    def __init__(self, img: Image.Image):
        img = img.convert("RGBA")
        self.size = img.size
        arr = np.asarray(img)
        self.alpha = arr[..., 3].copy()
        rgb = arr[..., :3]
        packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
        uniq, inv, counts = np.unique(packed.ravel(), return_inverse=True, return_counts=True)
        self.inverse = inv.astype(np.int32)
        self.counts = counts
        self.colors = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.uint8)

    @staticmethod
    def open(path: str | Path) -> "ImageData":
        with Image.open(path) as im:
            return ImageData(im)

    def render_array(self, rules: list[Rule]) -> np.ndarray:
        """(h, w, 4) uint8 RGBA."""
        pal_rules = [r for r in rules if r.enabled and r.mode == "palette"]
        base = self.base_palette() if pal_rules else None
        forbid = self._non_touching_pairs(pal_rules, base) if len(pal_rules) >= 2 else set()
        lut = apply_rules(self.colors, rules, base, forbid)
        w, h = self.size
        rgba = np.empty((h * w, 4), dtype=np.uint8)
        rgba[:, :3] = lut[self.inverse]
        rgba[:, 3] = self.alpha.ravel()
        if len(pal_rules) >= 2:
            self._spatial_refine(rgba, pal_rules, base, forbid)
        return rgba.reshape(h, w, 4)

    def _spatial_refine(self, rgba, pal_rules, base, forbid, radius: int = 4):
        """Color alone can't always tell which flat color a blend pixel came from:
        a dark iris shade can look exactly like 'body yellow + outline', compression
        noise can make an outline pixel look like 'eye + outline'. Neighbourhood can.

        Mostly-pure pixels (core: >= 70% one rule's source) are trusted. Every other pixel
        that involves a rule is given to the rule with the most core pixels within
        `radius` px; ties, or no core nearby at all (e.g. a highlight boxed in by the
        pupil and the outline), keep the color-based choice.

        Votes never cross the outline: light pixels are split into regions walled
        off by dark pixels (the line art), and a pixel may only pick a rule whose
        core exists in its own region. So body pixels next to an eye can't turn
        eye-colored, and an iris shade can't turn body-colored."""
        w, h = self.size
        rgb = self.colors.astype(np.float64) / 255.0
        n = len(pal_rules)
        self._forbid = forbid
        lab_px, core_px, comp, has, dom, absorb = self._regions(rgb, pal_rules, base, forbid)
        moves = [(np.nonzero(absorb)[0], dom[comp[absorb]])]

        def box_count(mask2d):
            c = np.cumsum(np.pad(mask2d, ((0, 0), (radius + 1, radius)), constant_values=0)
                          .astype(np.int32), axis=1)
            row = (c[:, 2 * radius + 1:] - c[:, :-(2 * radius + 1)]).astype(np.int32)
            c = np.cumsum(np.pad(row, ((radius + 1, radius), (0, 0))), axis=0)
            return (c[2 * radius + 1:] - c[:-(2 * radius + 1)]).astype(np.int16).ravel()

        cand = (lab_px >= 0) & ~core_px & ~absorb
        if not cand.any():
            self._apply_moves(rgba, rgb, pal_rules, base, moves)
            return
        score = np.zeros((n, int(cand.sum())), dtype=np.float32)
        for k in range(n):
            score[k] = box_count((core_px & (lab_px == k)).reshape(h, w))[cand]
        cur = lab_px[cand]
        ar = np.arange(len(cur))
        score[cur, ar] += 0.5                             # ties keep the color-based label
        c_of = comp[cand]
        in_region = c_of > 0                              # dark outline pixels: plain local vote
        allowed = has[c_of].T > 0                         # (n, m)
        any_allowed = allowed.any(axis=0)
        restrict = in_region & any_allowed
        score[:, restrict] = np.where(allowed[:, restrict], score[:, restrict], -1)
        new = np.argmax(score, axis=0)
        # region has rule cores but none within radius: take the region's dominant rule
        weak = restrict & (score.max(axis=0) < 1)
        new[weak] = np.argmax(has[c_of[weak]], axis=1)
        # region without any rule core -> color-based label stays

        cand_idx = np.nonzero(cand)[0]
        ch = new != cur
        moves.append((cand_idx[ch], new[ch]))
        self._apply_moves(rgba, rgb, pal_rules, base, moves)

    def _regions(self, rgb, pal_rules, base, forbid):
        """Color labels + line-art regions. Returns per-pixel label, core mask,
        region id, per-region core counts, region's dominant rule and the 'absorb'
        mask: pixels of another rule inside a region dominated by a small rule (an
        iris walled in by line art takes over even pure-looking body-colored
        highlight pixels; never the other way round - the main fill region must
        not swallow eyes/ears touching it)."""
        from scipy import ndimage
        w, h = self.size
        n = len(pal_rules)
        _, label, share, dist = palette_map(rgb, pal_rules, base, details=True, forbid=forbid)
        lab_px = label[self.inverse]
        core_px = ((label >= 0) & (share >= 0.7) & (dist < 0.05))[self.inverse]
        light_u = rgb_to_oklab(rgb)[:, 0] >= 0.55     # darker = line art = wall
        comp, n_comp = ndimage.label(light_u[self.inverse].reshape(h, w))
        comp = comp.ravel()
        has = np.zeros((n_comp + 1, n), dtype=np.int64)
        sel = core_px & (comp > 0)
        np.add.at(has, (comp[sel], lab_px[sel]), 1)
        main = int(np.argmax(has.sum(axis=0)))
        dom = np.argmax(has, axis=1)
        tot = has.sum(axis=1)
        # Small walled-in regions (an iris) where a small rule has a real presence
        # belong to that rule even if as many pixels look like the main fill: iris
        # highlights are often painted in nearly the body color.
        minor_has = has.copy()
        minor_has[:, main] = -1
        best_minor = np.argmax(minor_has, axis=1)
        bm_count = has[np.arange(n_comp + 1), best_minor]
        small = tot < 0.02 * max(int(has[:, main].max()), 1)
        dom = np.where(small & (bm_count >= 0.25 * tot) & (bm_count >= 3), best_minor, dom)
        # Pieces of an iris cut off by the pupil line (a pale highlight with no true
        # eye-colored pixel of its own): a small region hugging a small-rule region
        # belongs to that rule too.
        sizes_c = np.bincount(comp, minlength=n_comp + 1)
        small_px = sizes_c < 0.02 * max(int(sizes_c[1:].max()) if n_comp else 1, 1)
        small_px[0] = False
        orphan_c = small_px & (dom == main)
        adopted = np.zeros(n_comp + 1, dtype=bool)
        for k in range(n):
            if k == main:
                continue
            owner_c = (dom == k)
            owner_c[0] = False
            if not owner_c.any():
                continue
            near = _dilate(owner_c[comp].reshape(h, w), 3).ravel()
            cand_c = orphan_c[comp] & near
            if cand_c.any():
                frac = np.bincount(comp[cand_c], minlength=n_comp + 1) / np.maximum(sizes_c, 1)
                take = orphan_c & ~adopted & (frac >= 0.3)
                dom = np.where(take, k, dom)
                adopted |= take
        absorb_c = (dom != main) & (adopted | ((tot > 0) & (has[np.arange(n_comp + 1), dom] >= 0.25 * np.maximum(tot, 1))))
        absorb_c[0] = False
        absorb = absorb_c[comp] & (lab_px >= 0) & (lab_px != dom[comp])
        # a region handed to a rule allows only that rule in the later local vote
        has = has.copy()
        keep = has[absorb_c, dom[absorb_c]] if absorb_c.any() else None
        has[absorb_c] = 0
        if absorb_c.any():
            has[absorb_c, dom[absorb_c]] = np.maximum(keep, 1)
        # Specks: a few pixels that look exactly like another rule's color inside a
        # region (JPEG noise on the body that matches the eye color) -> region's rule.
        foreign = core_px & (comp > 0) & (lab_px != dom[comp]) & ~absorb
        if foreign.any():
            blobs, nb = ndimage.label(foreign.reshape(h, w), structure=np.ones((3, 3)))
            blobs = blobs.ravel()
            sizes = np.bincount(blobs)
            speck = foreign & (sizes[blobs] < self.SPECK_PX)
            # a rule with < 1% of a region's core pixels is noise in that region
            tot_now = has.sum(axis=1)
            share_in_region = has[comp, np.maximum(lab_px, 0)] / np.maximum(tot_now[comp], 1)
            speck |= foreign & (share_in_region < 0.01)
            absorb |= speck
            # and it is no longer a candidate rule there for the local vote
            insignificant = has < 0.01 * tot_now[:, None]
            has = np.where(insignificant & (np.arange(n)[None, :] != dom[:, None]), 0, has)
        return lab_px, core_px, comp, has, dom, absorb

    def _non_touching_pairs(self, pal_rules, base, min_contact: int = 30):
        """Rule pairs whose colors never touch in this image (e.g. body and eye are
        always separated by line art). A 'body + eye' blend is then impossible, so
        it is not offered: otherwise a slightly over-saturated body pixel (JPEG noise)
        reads as '75% body + 25% eye' and comes out with an eye-colored tint.
        Contact = core pixels of the two rules directly adjacent, after region
        absorption (so a body-colored highlight inside an iris doesn't count)."""
        w, h = self.size
        rgb = self.colors.astype(np.float64) / 255.0
        n = len(pal_rules)
        lab_px, core_px, comp, has, dom, absorb = self._regions(rgb, pal_rules, base, None)
        eff = lab_px.copy()
        eff[absorb] = dom[comp[absorb]]
        maps = [(core_px & (eff == k)).reshape(h, w) for k in range(n)]
        grown = [_dilate(m, 1) for m in maps]
        forbid = set()
        for i in range(n):
            for j in range(i + 1, n):
                contact = int((grown[i] & maps[j]).sum())
                smaller = min(int(maps[i].sum()), int(maps[j].sum()))
                # a few noise pixels next to line art are not real contact
                if contact < max(min_contact, 0.02 * smaller):
                    forbid.add((i, j))
        return forbid

    def _apply_moves(self, rgba, rgb, pal_rules, base, moves):
        """Recolor pixels re-assigned to rule k using only blends that involve k."""
        n = len(pal_rules)
        px_all = np.concatenate([m[0] for m in moves])
        k_all = np.concatenate([m[1] for m in moves])
        for k in range(n):
            px = px_all[k_all == k]
            if not len(px):
                continue
            idx = np.unique(self.inverse[px])
            alt = palette_map(rgb[idx], pal_rules, base, exclude=[j for j in range(n) if j != k],
                              forbid=getattr(self, "_forbid", None))
            lut_k = np.zeros((len(rgb), 3), dtype=np.uint8)
            lut_k[idx] = np.clip(np.round(alt * 255), 0, 255).astype(np.uint8)
            rgba[px, :3] = lut_k[self.inverse[px]]

    def render(self, rules: list[Rule]) -> Image.Image:
        return Image.fromarray(self.render_array(rules), "RGBA")

    def base_palette(self, k: int = 14) -> list[str]:
        if getattr(self, "_base_palette", None) is None:
            self._base_palette = [hx for hx, _ in analyze_palette(self, k=k)]
        return self._base_palette

    def pixel_color(self, x: int, y: int) -> str:
        w, h = self.size
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        return rgb_to_hex(self.colors[self.inverse[y * w + x]])


# --------------------------------------------------------------------------
# Palette analysis: weighted k-means in OKLab over unique colors
# --------------------------------------------------------------------------

def analyze_palette(data: ImageData, k: int = 10, iters: int = 25, seed: int = 0):
    """Returns list of (hex, share 0..1) sorted by share."""
    lab = rgb_to_oklab(data.colors.astype(np.float64) / 255.0)
    w = data.counts.astype(np.float64)
    # Ignore fully transparent pixels? Alpha is per-pixel, colors are RGB-only;
    # for typical sheets this is fine. Weighted kmeans++ init:
    rng = np.random.default_rng(seed)
    k = min(k, len(lab))
    centers = [lab[np.argmax(w)]]
    for _ in range(1, k):
        d2 = np.min([np.sum((lab - c) ** 2, axis=1) for c in centers], axis=0)
        # sqrt(weight) keeps the huge background from dominating the seeding
        p = d2 * np.sqrt(w)
        if p.sum() <= 0:
            break
        centers.append(lab[rng.choice(len(lab), p=p / p.sum())])
    centers = np.array(centers)
    for _ in range(iters):
        lbl = np.argmin(((lab[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        for j in range(len(centers)):
            m = lbl == j
            if m.any():
                centers[j] = np.average(lab[m], axis=0, weights=w[m])
    lbl = np.argmin(((lab[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    out = []
    total = w.sum()
    for j in range(len(centers)):
        m = lbl == j
        if not m.any():
            continue
        # report the most common real color in the cluster (crisper than the mean)
        rep = data.colors[m][np.argmax(w[m])]
        out.append((rgb_to_hex(rep), w[m].sum() / total))
    out.sort(key=lambda t: -t[1])
    return out


# --------------------------------------------------------------------------
# File helpers (PNG + animated GIF)
# --------------------------------------------------------------------------

def sheet_grid_for_gif(gif_path, sheet_path, tol: float = 1.0):
    """If the GIF is this sprite sheet sliced into cells (row-major), return
    (cols, rows), else None. Checks first/last frame against the sheet cells."""
    with Image.open(gif_path) as g, Image.open(sheet_path) as s:
        fw, fh = g.size
        sw, sh = s.size
        n = getattr(g, "n_frames", 1)
        if sw % fw or sh % fh or (sw // fw) * (sh // fh) < n:
            return None
        cols, rows = sw // fw, sh // fh
        sheet = s.convert("RGB")
        for i in (0, n - 1):
            g.seek(i)
            f = np.asarray(g.convert("RGB"), dtype=np.int16)
            c, r = i % cols, i // cols
            cell = np.asarray(sheet.crop((c * fw, r * fh, (c + 1) * fw, (r + 1) * fh)), dtype=np.int16)
            if np.abs(cell - f).mean() > tol:
                return None
        return cols, rows


def sheet_to_gif(sheet: Image.Image, dst, frame_size, n_frames, cols, duration=100, loop=0):
    fw, fh = frame_size
    frames = [sheet.crop(((i % cols) * fw, (i // cols) * fh, (i % cols + 1) * fw, (i // cols + 1) * fh))
              .convert("RGB") for i in range(n_frames)]
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=duration, loop=loop, disposal=2)


def recolor_file(src: str | Path, dst: str | Path, rules: list[Rule]):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        n = getattr(im, "n_frames", 1)
        if n > 1:
            frames, durations = [], []
            for i in range(n):
                im.seek(i)
                frames.append(ImageData(im.convert("RGBA")).render(rules))
                durations.append(im.info.get("duration", 100))
            frames[0].save(dst, save_all=True, append_images=frames[1:],
                           duration=durations, loop=im.info.get("loop", 0), disposal=2)
            return
    ImageData.open(src).render(rules).save(dst)
