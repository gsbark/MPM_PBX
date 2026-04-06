import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon
import random

# Parameters
domain_size = 1.0
n_polygons = 100
min_radius, max_radius = 0.05, 0.1   # avoid very small polygons
min_sides, max_sides = 10, 15
margin_between = 0.01                 # spacing between polygons
boundary_margin = 0.01                # margin from domain boundary
max_aspect_ratio = 1.5                # reject shapes that are too elongated

random.seed(0)
np.random.seed(0)

def generate_convex_polygon(cx, cy, r, n_vertices):
    """Generate a convex polygon centered at (cx, cy) with radius r."""
    angles = np.sort(np.random.rand(n_vertices) * 2 * np.pi)
    radii = r * (0.8 + 0.4 * np.random.rand(n_vertices))  # slight variation for non-perfect circle
    pts = np.array([[cx + radii[i] * np.cos(a), cy + radii[i] * np.sin(a)] for i, a in enumerate(angles)])
    hull = Polygon(pts).convex_hull
    return np.array(hull.exterior.coords)[:-1]  # remove closing point

def is_good_shape(polygon):
    """Check if polygon aspect ratio is acceptable."""
    minx, miny, maxx, maxy = polygon.bounds
    width = maxx - minx
    height = maxy - miny
    aspect = max(width / height, height / width)
    return aspect < max_aspect_ratio

polygons = []
tries = 0
max_tries = 50000

while len(polygons) < n_polygons and tries < max_tries:
    tries += 1
    decay_factor = 1 - 0.6 * (tries / max_tries)   # shrink up to 50%
    r = np.random.uniform(min_radius*decay_factor, max_radius*decay_factor)
    cx = np.random.uniform(0.25+boundary_margin + r, 0.25+domain_size - boundary_margin - r)
    cy = np.random.uniform(0.25+boundary_margin + r, 0.25+domain_size - boundary_margin - r)
    n_sides = random.randint(min_sides, max_sides)

    new_poly = generate_convex_polygon(cx, cy, r, n_sides)
    p_shape = Polygon(new_poly)

    # Check bounds and aspect ratio
    if (not (0.25 <= new_poly[:, 0].min() and new_poly[:, 0].max() <= domain_size +0.25 and
             0.25 <= new_poly[:, 1].min() and new_poly[:, 1].max() <= domain_size +0.25)):
        continue
    if not is_good_shape(p_shape):
        continue

    # Check for overlap (with margin)
    overlap = any(p_shape.buffer(margin_between).intersects(Polygon(p)) for p in polygons)
    if not overlap:
        polygons.append(new_poly)

print(len(polygons),tries)
# if len(polygons) < n_polygons:
#     raise RuntimeError("Could not place all polygons—try fewer polygons or smaller radii.")

# Print coordinates
for i, poly in enumerate(polygons, 1):
    print(f"\nPolygon {i} coordinates:")
    print(np.round(poly, 4).tolist())


# import pickle

# # Save the list
# with open('polygons.pkl', 'wb') as f:
#     pickle.dump(polygons, f)

# Plot results
fig, ax = plt.subplots(figsize=(6, 6))
for poly in polygons:
    ax.fill(poly[:, 0], poly[:, 1], alpha=0.5, edgecolor='black')
ax.set_xlim(0.25, 0.25+domain_size)
ax.set_ylim(0.25,0.25+ domain_size)
ax.set_aspect('equal')
ax.set_title("Convex Polygons (non-overlapping, margin-separated, balanced shapes)")
plt.show()
