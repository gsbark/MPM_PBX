import cv2
import numpy as np
from shapely.geometry import Polygon
import matplotlib.pyplot as plt

# --- Load the image ---
img = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)  # load as grayscale

# --- Threshold the image (white shapes become 255, background 0) ---
_, binary = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

# --- Find contours of the shapes ---
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# --- Convert contours to polygons ---
polygons = []
for cnt in contours:
    # simplify contour and convert to 2D points
    cnt = cnt.squeeze()/838  + 0.25 # shape (N,1,2) -> (N,2)
    #if len(cnt) >= 3:  # must have at least 3 points to make a polygon
    poly = Polygon(cnt)
        #if poly.is_valid and poly.area > 0:
    polygons.append(poly)


def current_volume_fraction():
    return sum(p.area for p in polygons) / 1
print(current_volume_fraction())


import pickle

# Save the list
with open('polygons.pkl', 'wb') as f:
    pickle.dump(polygons, f)


domain_size = 1
fig, ax = plt.subplots(figsize=(6, 6))
for poly in polygons:
    x, y = poly.exterior.xy
    ax.fill(x, y, alpha=0.5, edgecolor='black')




ax.set_xlim(0.25, 0.25+domain_size)
ax.set_ylim(0.25,0.25+ domain_size)
ax.set_aspect('equal')
ax.set_title("Convex Polygons (non-overlapping, margin-separated, balanced shapes)")
plt.show()


# # --- Optional: plot the polygons ---
# plt.imshow(binary, cmap='gray')
# for poly in polygons:
#     x, y = poly.exterior.xy
#     plt.plot(x, y, color='red')
# plt.show()

print(f"Extracted {len(polygons)} polygons")
