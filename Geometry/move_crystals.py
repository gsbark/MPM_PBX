from shapely.geometry import Polygon
from shapely import affinity
import numpy as np
import matplotlib.pyplot as plt
import cv2

# --- Load the image ---
img = cv2.imread("Geometry/test1.png", cv2.IMREAD_GRAYSCALE)  # load as grayscale

# --- Threshold the image (white shapes become 255, background 0) ---
_, binary = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

# --- Find contours of the shapes ---
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# --- Convert contours to polygons ---
polygons = []
for cnt in contours:
    # simplify contour and convert to 2D points
    cnt = cnt.squeeze()/img.shape[0]  + 0.25 # shape (N,1,2) -> (N,2)
    #if len(cnt) >= 3:  # must have at least 3 points to make a polygon
    poly = Polygon(cnt)
        #if poly.is_valid and poly.area > 0:
    polygons.append(poly)


def current_volume_fraction():
    return sum(p.area for p in polygons) / 1
print(current_volume_fraction())


import pickle

# Save the list



# # --- Optional: plot the polygons ---
# plt.imshow(binary, cmap='gray')
# for poly in polygons:
#     x, y = poly.exterior.xy
#     plt.plot(x, y, color='red')
# plt.show()

print(f"Extracted {len(polygons)} polygons")


# Example polygons
poly1 = polygons[0]
poly2 = polygons[1]

# Compute centroids
c1 = np.array([poly1.centroid.x, poly1.centroid.y])
c2 = np.array([poly2.centroid.x, poly2.centroid.y])

# Vector connecting the centroids
line_vec = c1 - c2
line_vec_unit = line_vec / np.linalg.norm(line_vec)

# Number of positions
n_positions = 5

# Fractional positions along the line (0=start, 1=end)
fractions = np.linspace(0.0, 0.05, n_positions)

# Store moved polygons
positions_poly1 = []
positions_poly2 = []

for f in fractions:
    # Move poly1 towards poly2
    shift1 = line_vec * f
    moved1 = affinity.translate(poly1, xoff=shift1[0], yoff=shift1[1])
    
    # Move poly2 towards poly1
    #shift2 = -line_vec * (1 - f)
    #moved2 = affinity.translate(poly2, xoff=shift2[0], yoff=shift2[1])
    
    positions_poly1.append(moved1)
    positions_poly2.append(poly2)

# Print centroid positions for verification
for i, (p1, p2) in enumerate(zip(positions_poly1, positions_poly2)):
   print(f"Position {i+1}:")
   print("  Poly1 centroid:", p1.centroid.x, p1.centroid.y)
   print("  Poly2 centroid:", p2.centroid.x, p2.centroid.y)

   domain_size = 1
   fig, ax = plt.subplots(figsize=(6, 6))
   #for poly in (p1,p2):
   x, y = p1.exterior.xy
   ax.fill(x, y, alpha=0.5, edgecolor='black')

   x, y = p2.exterior.xy
   ax.fill(x, y, alpha=0.5, edgecolor='black')

   ax.set_xlim(0.25, 0.25+domain_size)
   ax.set_ylim(0.25,0.25+ domain_size)
   ax.set_aspect('equal')
   ax.set_title("Convex Polygons (non-overlapping, margin-separated, balanced shapes)")

   #with open(f'Input/Parametric/new_polygons_{i}.pkl', 'wb') as f:
      #pickle.dump([p1,p2], f)


plt.show()