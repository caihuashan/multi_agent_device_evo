import cv2
import numpy as np

from .design import CAT, ROOT


class Vision:
    def __init__(self, camera, task):
        width, height = camera['render_px']
        self.focal = height / (2 * np.tan(np.deg2rad(camera['fov_deg'][1] / 2)))
        self.scale = (CAT['overhead']['height_m'] - .0406) / self.focal
        self.load_scale = (CAT['overhead']['height_m'] - (.09 if task == 'cylinder' else .04)) / self.focal
        self.origin = width / 2
        photo = cv2.imread(str(ROOT / 'assets' / 'maqueen.png'), cv2.IMREAD_GRAYSCALE)
        template = cv2.rotate(photo, cv2.ROTATE_90_COUNTERCLOCKWISE)
        self.pattern = cv2.resize(template, (round(.083/self.scale), round(.078/self.scale)), interpolation=cv2.INTER_AREA)
        self.last = None

    def locate(self, rgb, threshold=.24, kernel=3, min_area=.003, kraft_min=83, plastic_min=10):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        height, width = self.pattern.shape
        scores = cv2.matchTemplate(gray, self.pattern, cv2.TM_CCOEFF_NORMED)
        points = []
        for _ in range(2):
            _, score, _, (col, row) = cv2.minMaxLoc(scores)
            if score < threshold:
                return None
            points.append((col + width/2, row + height/2))
            scores[max(0,row-height):row+height, max(0,col-width):col+width] = -1
        if self.last is None:
            points.sort(key=lambda point: -point[1])
        elif np.linalg.norm(np.subtract(points, self.last)) > np.linalg.norm(np.subtract(points[::-1], self.last)):
            points.reverse()
        self.last = points
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        kraft = cv2.inRange(hsv, (6, kraft_min, 65), (25, 255, 255))
        plastic = cv2.inRange(hsv, (95, plastic_min, 40), (125, 100, 205))
        mask = cv2.morphologyEx(kraft | plastic, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or max(map(cv2.contourArea, contours)) < min_area / self.load_scale**2:
            return None
        col, row, span, extent = cv2.boundingRect(max(contours, key=cv2.contourArea))
        self.lateral = [(rgb.shape[0]/2-point[1])*self.scale for point in points]
        self.cargo_y = (rgb.shape[0]/2-row-extent/2)*self.load_scale
        return [(point[0]-self.origin)*self.scale for point in points], (col+span/2-self.origin)*self.load_scale


def controller(index, frame, force_n):
    if frame is None:
        return 0., 0.
    positions, cargo_x = frame
    limit = CAT['base']['unmeasured']['command_limit_rad_s']
    base = min(limit, 70 * (.25 - cargo_x))
    command = np.clip(base - 40*(positions[index]-positions[1-index]), 0, limit)
    return command, command
