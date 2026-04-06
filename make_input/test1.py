import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.spatial import Voronoi
from shapely.geometry import Polygon, Point, box
from shapely.affinity import translate, rotate
from shapely.ops import unary_union

# ==========================================================
# PARAMETERS
# ==========================================================
DOMAIN_SIZE = 1.0
TARGET_G_LARGE = 0.4
TARGET_G_TOTAL = 0.61
MAX_ATTEMPTS = 100
SHUFFLE_LIMIT = 10

np.random.seed(1)
random.seed(1)

domain = box(0, 0, DOMAIN_SIZE, DOMAIN_SIZE)


# ==========================================================
# HELPER: Convert Voronoi to bounded polygons
# ==========================================================
def voronoi_polygons(points, domain_box):
    vor = Voronoi(points)
    regions = []
    for region_index in vor.point_region:
        region = vor.regions[region_index]
        if not -1 in region and len(region) > 0:
            poly_pts = [vor.vertices[i] for i in region]
            poly = Polygon(poly_pts)
            clipped = poly.intersection(domain_box)
            if clipped.area > 0:
                regions.append(clipped)
    return regions


# ==========================================================
# STEP 1: GENERATE LARGE & SMALL VORONOI MICROSTRUCTURES
# ==========================================================
def generate_grain_library(n_large=40, n_small=200):

    # Large grains
    pts_large = np.random.rand(n_large, 2) * DOMAIN_SIZE
    large_polys = voronoi_polygons(pts_large, domain)

    # Small grains
    pts_small = np.random.rand(n_small, 2) * DOMAIN_SIZE
    small_polys = voronoi_polygons(pts_small, domain)

    return large_polys, small_polys


a,b = generate_grain_library(10,20)


# ==========================================================
# RANDOM TRANSFORM (rotation + translation)
# ==========================================================
def random_transform(poly):
    angle = random.uniform(0, 360)
    rotated = rotate(poly, angle, origin='centroid')

    minx, miny, maxx, maxy = rotated.bounds
    dx = random.uniform(-minx, DOMAIN_SIZE - maxx)
    dy = random.uniform(-miny, DOMAIN_SIZE - maxy)

    return translate(rotated, dx, dy)


# ==========================================================
# PACKING ALGORITHM
# ==========================================================
def pack_grains(large_lib, small_lib):

    placed = []
    total_area = DOMAIN_SIZE**2

    def current_volume_fraction():
        return sum(p.area for p in placed) / total_area

    def is_valid(new_poly):
        if not domain.contains(new_poly):
            return False
        for g in placed:
            if new_poly.buffer(5e-3).intersects(g):
                return False
        return True

    # --------------------------------------------
    # STEP 1: PLACE LARGE GRAINS
    # --------------------------------------------
    print("Placing large grains...")
    while current_volume_fraction() < TARGET_G_LARGE:

        grain = random.choice(large_lib)
        success = False

        for _ in range(MAX_ATTEMPTS):
            candidate = random_transform(grain)
            if is_valid(candidate):
                placed.append(candidate)
                success = True
                break

        if not success:
            print("Large grain packing jammed.")
            break

    print("Large fraction:", current_volume_fraction())
    
    # --------------------------------------------
    # STEP 2: PLACE SMALL GRAINS
    # --------------------------------------------
    shuffle_counter = 0

    while current_volume_fraction() < TARGET_G_TOTAL:

        grain = random.choice(small_lib)
        success = False

        for _ in range(MAX_ATTEMPTS):
            candidate = random_transform(grain)
            if is_valid(candidate):
                placed.append(candidate)
                success = True
                break

        if not success:
            shuffle_counter += 1
            print("Shuffling all grains slightly...")

            MAX_PERTURB = 0.02 * DOMAIN_SIZE  # small displacement

            # Try multiple relaxation sweeps
            for _ in range(20):

                for i in range(len(placed)):

                    original = placed[i]

                    dx = random.uniform(-MAX_PERTURB, MAX_PERTURB)
                    dy = random.uniform(-MAX_PERTURB, MAX_PERTURB)

                    moved = translate(original, dx, dy)

                    # Check domain
                    if not domain.contains(moved):
                        continue

                    # Check overlap with others
                    overlap = False
                    for j, other in enumerate(placed):
                        if i == j:
                            continue
                        if moved.intersects(other):
                            overlap = True
                            break

                    if not overlap:
                        placed[i] = moved  # accept move

                # After one sweep, try placing the grain again
                for _ in range(MAX_ATTEMPTS):
                    candidate = random_transform(grain)
                    if is_valid(candidate):
                        placed.append(candidate)
                        success = True
                        break

                if success:
                    break

            if shuffle_counter > SHUFFLE_LIMIT:
                print("Packing limit reached.")
                break

    print("Final fraction:", current_volume_fraction())
    return placed



# ==========================================================
# PLOTTING
# ==========================================================
def plot_microstructure(grains):
    fig, ax = plt.subplots(figsize=(6,6))

    for g in grains:
        x, y = g.exterior.xy
        ax.fill(x, y, edgecolor='black', linewidth=0.3)

    ax.set_xlim(0, DOMAIN_SIZE)
    ax.set_ylim(0, DOMAIN_SIZE)
    ax.set_aspect('equal')
    ax.set_title("PBX9501-like Bimodal Microstructure")
    plt.show()


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":

    large_library, small_library = generate_grain_library(100,300)
    packed_grains = pack_grains(large_library, small_library)
    plot_microstructure(packed_grains)
