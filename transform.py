import cv2
import numpy as np


def order_points(pts):
  rect = np.zeros((4, 2), dtype="float32")

  s = pts.sum(axis=1)
  rect[0] = pts[np.argmin(s)]
  rect[2] = pts[np.argmax(s)]

  diff = np.diff(pts, axis=1)
  rect[1] = pts[np.argmin(diff)]
  rect[3] = pts[np.argmax(diff)]

  return rect


def four_point_transform(image, pts, max_dim=1200):
  rect = order_points(pts)
  (tl, tr, br, bl) = rect

  widthA = np.linalg.norm(br - bl)
  widthB = np.linalg.norm(tr - tl)
  maxWidth = max(int(widthA), int(widthB))

  heightA = np.linalg.norm(tr - br)
  heightB = np.linalg.norm(tl - bl)
  maxHeight = max(int(heightA), int(heightB))

  largest = max(maxWidth, maxHeight)
  if max_dim and largest > max_dim:
    scale = max_dim / largest
    maxWidth = max(1, int(round(maxWidth * scale)))
    maxHeight = max(1, int(round(maxHeight * scale)))

  dst = np.array(
      [
          [0, 0],
          [maxWidth - 1, 0],
          [maxWidth - 1, maxHeight - 1],
          [0, maxHeight - 1],
      ],
      dtype="float32",
  )

  M = cv2.getPerspectiveTransform(rect, dst)
  return cv2.warpPerspective(image, M, (maxWidth, maxHeight))