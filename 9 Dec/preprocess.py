import cv2
import pytesseract as pyt
from time import sleep
from devfunc import *
import numpy as np

#Runs webcam until user presses 'q', then return that frame for processing
image = pic()
# process1, applies preprocessing to an image using Gaussian blur, grayscale conversion, morphological closing, and normalization
res, mask = process1(image)
best_cnt, mean_thresh = process2(res)
if best_cnt is not None and len(best_cnt) > 0:
        cv2.drawContours(mask, [best_cnt], -1, 255, -1)
        cv2.drawContours(mask, [best_cnt], -1, 255, -1)
else:
        print("Invalid contour: best_cnt is empty or None")

output = cv2.bitwise_and(res, mask)
# mean_thresh = cv2.adaptiveThreshold(output, 255, 0, 1, 33, 2)
cv2.imshow("output 01", output)
cv2.waitKey(100)
'''
#  testing
_, pitch_black = cv2.threshold(output, 245, 255, cv2.THRESH_TOZERO)
# removing noise
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))  # Adjust size as needed
mean_thresh = cv2.morphologyEx(pitch_black, cv2.MORPH_OPEN, kernel)
'''

p = point(output)

cv2.imshow("final", centeroid(p,image))
cv2.waitKey(0)
