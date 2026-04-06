import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, box

# ==========================
# PARAMETERS
# ==========================
domain_size = 1.0
origin = 0.25
n_seeds = 20
max_aspect_ratio = 2.0
lloyd_iterations = 25
target_volume_fraction = 0.7   # solid fraction after erosion
np.random.seed(10)

smoothing_radius = 0.01

domain = box(origin, origin,
             origin + domain_size,
             origin + domain_size)
domain_area = domain.area

# ==========================
# INITIAL SEEDS
# ==========================
points = origin + np.random.rand(n_seeds, 2) * domain_size

# ==========================
# VORONOI + CLIPPING
# ==========================
def compute_cells(points):
    padding = domain_size * 10
    extra = np.array([
        [origin - padding, origin - padding],
        [origin - padding, origin + domain_size + padding],
        [origin + domain_size + padding, origin - padding],
        [origin + domain_size + padding, origin + domain_size + padding],
    ])
    all_pts = np.vstack([points, extra])
    vor = Voronoi(all_pts)

    cells = []
    for i in range(len(points)):
        region_index = vor.point_region[i]
        verts = vor.regions[region_index]
        if -1 in verts or len(verts) == 0:
            cells.append(None)
            continue
        poly = Polygon(vor.vertices[verts])
        clipped = poly.intersection(domain)
        cells.append(clipped if clipped.area > 1e-8 else None)
    return cells

# ==========================
# ASPECT RATIO (BOUNDING BOX)
# ==========================
def aspect_ratio(poly):
    minx, miny, maxx, maxy = poly.bounds
    w = maxx - minx
    h = maxy - miny
    return max(w / h, h / w) if w > 0 and h > 0 else np.inf

# ==========================
# LLOYD RELAXATION
# ==========================
for it in range(lloyd_iterations):
    cells = compute_cells(points)
    new_points = []
    ars = []

    for i, cell in enumerate(cells):
        if cell is None:
            new_points.append(points[i])
            continue
        new_points.append(np.array(cell.centroid.coords[0]))
        ars.append(aspect_ratio(cell))

    points = np.array(new_points)
    max_ar = max(ars)
    print(f"Lloyd iter {it+1}: max aspect ratio = {max_ar:.3f}")

    if max_ar < max_aspect_ratio:
        break


# ==========================
# SMOOTHING FUNCTION (REMOVE SHARP CORNERS)
# ==========================
def smooth_polygon(poly, r):
    if poly.is_empty:
        return poly
    # morphological opening: trims sharp corners
    return poly.buffer(-r).buffer(r)

# Final CVT cells
cells = compute_cells(points)

# ==========================
# APPLY CORNER SMOOTHING
# ==========================
smoothed_cells = []
for c in cells:
    if c is None:
        continue
    smoothed = smooth_polygon(c, smoothing_radius)
    if not smoothed.is_empty and smoothed.area > 1e-8:
        smoothed_cells.append(smoothed)

# ==========================
# VOLUME FRACTION VIA EROSION
# ==========================
def volume_fraction(delta):
    area = 0.0
    for c in smoothed_cells:
        eroded = c.buffer(-delta)
        if not eroded.is_empty:
            area += eroded.area
    return area / domain_area

# Bisection on erosion thickness
d_lo, d_hi = 0.0, domain_size * 0.2

for _ in range(40):
    d_mid = 0.5 * (d_lo + d_hi)
    if volume_fraction(d_mid) > target_volume_fraction:
        d_lo = d_mid
    else:
        d_hi = d_mid

delta = 0.5 * (d_lo + d_hi)
achieved_vf = volume_fraction(delta)

print(f"Target VF:   {target_volume_fraction:.4f}")
print(f"Achieved VF: {achieved_vf:.4f}")
print(f"Erosion thickness δ = {delta:.5f}")

# ==========================
# FINAL ERODED CELLS
# ==========================
final_cells = []
for c in smoothed_cells:
    eroded = c.buffer(-delta)
    if not eroded.is_empty:
        final_cells.append(eroded)

import pickle

# Save the list
with open('polygons.pkl', 'wb') as f:
    pickle.dump(final_cells, f)
# ==========================
# PLOT
# ==========================
fig, ax = plt.subplots(figsize=(6,6))

# Original CVT
for c in cells:
    if c is not None:
        x, y = c.exterior.xy
        ax.plot(x, y, color='gray', linewidth=0.5)

# Final geometry
for c in final_cells:
    x, y = c.exterior.xy
    ax.fill(x, y, alpha=0.7, edgecolor='black')

ax.set_xlim(origin, origin + domain_size)
ax.set_ylim(origin, origin + domain_size)
ax.set_aspect('equal')
ax.set_title(f"CVT + Smoothed Corners + Shrink (VF ≈ {achieved_vf:.3f})")
plt.show()
