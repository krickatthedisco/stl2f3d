"""Axial sections for fallback hole cuts. Coordinates are radius and depth in mm."""
import math


def section(f):
    radius = f["diameter"] / 2
    depth = f["depth"]
    tip = f.get("tip_angle", 180)
    if min(radius, depth, tip) <= 0 or tip > 180:
        raise ValueError("Invalid drill dimensions")
    mouth, shoulder = radius, 0
    if f["kind"] == "countersink":
        mouth = f["cs_diameter"] / 2
        if not 0 < f["cs_angle"] < 180:
            raise ValueError("Invalid countersink angle")
        shoulder = (mouth - radius) / math.tan(math.radians(f["cs_angle"] / 2))
    elif f["kind"] == "counterbore":
        mouth, shoulder = f["cb_diameter"] / 2, f["cb_depth"]
    elif f["kind"] != "simple":
        raise ValueError("Unknown hole type")
    if f["kind"] != "simple" and not (mouth > radius and 0 < shoulder < depth):
        raise ValueError("Invalid shoulder dimensions")
    # Start outside the entry plane. Keep the cone's nominal radius at depth zero.
    points = [(0, -.1), (mouth, -.1)]
    if shoulder:
        points.extend([(mouth, 0 if f["kind"] == "countersink" else shoulder),
                       (radius, shoulder)])
    points.append((radius, depth))
    extra = radius / math.tan(math.radians(tip / 2)) if tip < 179.9 and not f.get("through") else 0
    points.append((0, depth + extra))
    if not all(math.isfinite(x) for point in points for x in point):
        raise ValueError("Non-finite hole section")
    return points
