import cv2
import numpy as np
import json
from skimage.morphology import thin
from PIL import Image
import sqlite3

# -------------------------------
# Step 1: Load Binarized Image
# -------------------------------
image_path = "2_1_gaussian.png"
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# -------------------------------
# Step 2: Hilditch Thinning
# -------------------------------
binary_normalized = binary // 255
skeleton = thin(binary_normalized)
skeleton_img = (skeleton * 255).astype(np.uint8)

# -------------------------------
# Step 3: Crossing Number Method
# -------------------------------
minutiae = []
rows, cols = skeleton_img.shape

for i in range(1, rows - 1):
    for j in range(1, cols - 1):
        if skeleton_img[i, j] == 255:
            neighbors = [
                skeleton_img[i-1, j], skeleton_img[i-1, j+1],
                skeleton_img[i, j+1], skeleton_img[i+1, j+1],
                skeleton_img[i+1, j], skeleton_img[i+1, j-1],
                skeleton_img[i, j-1], skeleton_img[i-1, j-1],
                skeleton_img[i-1, j]
            ]
            neighbors = [1 if x == 255 else 0 for x in neighbors]

            cn = sum(abs(neighbors[k] - neighbors[k+1]) for k in range(8)) // 2

            if cn == 1:
                minutiae.append((i, j, "Ridge Ending"))
            elif cn == 3:
                minutiae.append((i, j, "Bifurcation"))

# -------------------------------
# Step 4: Generate Template
# -------------------------------
template = []
for x, y, mtype in minutiae:
    template.append({
        "x": int(x),
        "y": int(y),
        "type": mtype
    })

# -------------------------------
# Step 5: Assign Unique ID
# -------------------------------
fingerprint_id = "FP_001"

# -------------------------------
# Step 6: Create DB & Store
# -------------------------------
conn = sqlite3.connect("fingerprint_db.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS fingerprint_data (
    fingerprint_id TEXT,
    fingerprint_image BLOB,
    template TEXT
)
""")

with open(image_path, "rb") as f:
    img_blob = f.read()

cursor.execute("""
INSERT INTO fingerprint_data VALUES (?, ?, ?)
""", (fingerprint_id, img_blob, json.dumps(template)))

conn.commit()
conn.close()

# -------------------------------
# Step 7: Save Minutiae Visualization
# -------------------------------
output_img = cv2.cvtColor(skeleton_img, cv2.COLOR_GRAY2BGR)

for x, y, mtype in minutiae:
    if mtype == "Ridge Ending":
        cv2.circle(output_img, (y, x), 3, (0, 0, 255), -1)
    else:
        cv2.circle(output_img, (y, x), 3, (255, 0, 0), -1)

cv2.imwrite("minutiae_output.png", output_img)

print("✔ Fingerprint processed successfully")
print(f"✔ Minutiae extracted: {len(minutiae)}")
print("✔ Template generated and stored")


# -------------------------------
# STEP 1: Generate Fingerprint Template
# -------------------------------
fingerprint_id = "FP_001"   # unique ID

template = {
    "fingerprint_id": fingerprint_id,
    "minutiae_count": len(minutiae),
    "minutiae": []
}

for x, y, mtype in minutiae:
    template["minutiae"].append({
        "x": int(x),
        "y": int(y),
        "type": mtype
    })

# Save template to file (optional but recommended)
with open("fingerprint_template.json", "w") as f:
    json.dump(template, f, indent=4)

print("✔ Fingerprint template generated")


# -------------------------------
# DATABASE CONFIG
# -------------------------------
DB_NAME = "fingerprint_database.db"
TABLE_NAME = "fingerprints_new"

# -------------------------------
# CONNECT TO DATABASE
# -------------------------------
conn = sqlite3.connect(DB_NAME)
cursor = conn.cursor()

# -------------------------------
# CREATE TABLE
# -------------------------------
cursor.execute(f"""
CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
    fingerprint_id TEXT PRIMARY KEY,
    fingerprint_image BLOB,
    fingerprint_template TEXT
)
""")

# -------------------------------
# PREPARE DATA
# -------------------------------
fingerprint_id = "SN_001"   # unique ID

# Read fingerprint image as binary
with open(image_path, "rb") as f:
    fingerprint_blob = f.read()

# Convert template to JSON
fingerprint_template_json = json.dumps(template)

# -------------------------------
# INSERT INTO DATABASE
# -------------------------------
cursor.execute(f"""
INSERT OR REPLACE INTO {TABLE_NAME}
(fingerprint_id, fingerprint_image, fingerprint_template)
VALUES (?, ?, ?)
""", (fingerprint_id, fingerprint_blob, fingerprint_template_json))

conn.commit()
conn.close()

print("✔ Fingerprint data stored in database successfully")
