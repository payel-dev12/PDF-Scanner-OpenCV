import argparse
import cv2
import imutils
import numpy as np
from skimage.filters import threshold_local
from transform import four_point_transform


def resize_for_display(img, max_width=900, max_height=700):
  h, w = img.shape[:2]
  scale = min(max_width / w, max_height / h, 1.0)
  if scale < 1.0:
    return cv2.resize(
        img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )
  return img


ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="Path to document image")
args = vars(ap.parse_args())

image = cv2.imread(args["image"])
if image is None:
  print("Error: Image not found!")
  raise SystemExit(1)

# Resize working copy for fast contour detection; keep orig for full-res warp
orig = image.copy()
image = imutils.resize(image, height=500)
ratio = orig.shape[0] / float(image.shape[0])

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)
edged = cv2.Canny(gray, 75, 200)

print("STEP 1: Edge Detection")
cv2.imshow("Original Image", image)
cv2.imshow("Edged Image", edged)

cnts = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
cnts = imutils.grab_contours(cnts)
cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]

screenCnt = None
for c in cnts:
  peri = cv2.arcLength(c, True)
  approx = cv2.approxPolyDP(c, 0.02 * peri, True)
  if len(approx) == 4:
    screenCnt = approx
    break

print("STEP 2: Document Outline")
if screenCnt is not None:
  outline = image.copy()
  cv2.drawContours(outline, [screenCnt], -1, (0, 255, 0), 2)
  cv2.imshow("Document Outline", outline)

  print("STEP 3: Perspective Transformation")
  warped = four_point_transform(orig, screenCnt.reshape(4, 2) * ratio)
  cv2.imshow("Scanned Document", resize_for_display(warped))

  warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
  T = threshold_local(warped_gray, 11, offset=10, method="gaussian")
  scanned = (warped_gray > T).astype("uint8") * 255

  # Save at full resolution (or cap width if you want smaller files)
  cv2.imwrite("ScannedDocument.jpg", scanned)
  print("Scanned document saved successfully!")

  print("STEP 4: Final Scanned Document")
  cv2.imshow("Final Scanned Document", resize_for_display(scanned))
else:
  print("No 4-point document contour found.")

cv2.waitKey(0)
cv2.destroyAllWindows()