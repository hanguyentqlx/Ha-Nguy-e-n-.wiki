import cv2 as cv
from ppadb.client import Client
import numpy as np
import os


haystack_img = cv.imread('anh_nen.jpg', cv.IMREAD_UNCHANGED)
needle_img = cv.imread('zaloaa.jpg', cv.IMREAD_UNCHANGED)


result = cv.matchTemplate(haystack_img, needle_img, cv.TM_CCOEFF)

min_val, max_val, min_loc, max_loc = cv.minMaxLoc(result)

print('Best match top left position: %s' % str(max_loc))
print('Best match confidence: %s' % max_val)