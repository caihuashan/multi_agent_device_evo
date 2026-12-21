import cv2
import numpy as np


last = None


def step(rgb, time_s):
    global last
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = template.shape
    scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    points = []
    for _ in range(2):
        _, score, _, (col, row) = cv2.minMaxLoc(scores)
        if score < detector['threshold']:
            return None
        points.append((col + width/2, row + height/2))
        scores[max(0,row-height):row+height, max(0,col-width):col+width] = -1
    if last is None:
        points.sort(key=lambda point: -point[1])
    elif np.linalg.norm(np.subtract(points, last)) > np.linalg.norm(np.subtract(points[::-1], last)):
        points.reverse()
    last = points
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    kraft = cv2.inRange(hsv, (6, detector['kraft_min'], 65), (25, 255, 255))
    plastic = cv2.inRange(hsv, (95, detector['plastic_min'], 40), (125, 100, 205))
    kernel = detector['kernel']
    mask = cv2.morphologyEx(kraft | plastic, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scale = calibration['load_scale']
    if not contours or max(map(cv2.contourArea, contours)) < detector['min_area'] / scale**2:
        return None
    col, row, span, extent = cv2.boundingRect(max(contours, key=cv2.contourArea))
    origin = rgb.shape[1]/2
    ax, bx = [(point[0]-origin)*calibration['scale'] for point in points]
    return ax, bx, (col+span/2-origin)*scale, (rgb.shape[0]/2-row-extent/2)*scale
