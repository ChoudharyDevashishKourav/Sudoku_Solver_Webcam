import sys

import cv2
import numpy as np

from devfunc import *

'''START'''
img1 = cv2.imread("sudoku01.png")
img2, res2BGR, mask = process1(img1)
best_cnt, img3 = process2(img2)
"""Finding Points"""
mask = draw_cnt(best_cnt, mask) # mask img proposed sudoku grid
bit_wise_and = cv2.bitwise_and(img2, mask) # cropping img into proposed sudoku grid
ovlap_co_img = hv_overlap(bit_wise_and) # img containing overlap of vertical and horizontal lines
bm, flag = centroid(ovlap_co_img, img1) # coordinates of point
"""Filtering Points"""
filtered_points, filtered_rows, corner_of_grid = arrange_and_filter(bm)
filtered_points_img = draw_grid_on_image(filtered_rows, img1) # image containing fitered points
# cv2.imshow("filtered point on image", filtered_points_img)
'''Wraping Image'''
warped_image = warp(corner_of_grid, img2)
'''Splitting into 81 boxes'''
boxes = splitBoxes(warped_image)
processed_boxes = []
for box in boxes:
    processed_boxes.append(preprocess_box(box))

# img_to_display = [ img3, bit_wise_and]
# cv2.imshow("grid",np.hstack(img_to_display))
imgfinal = overlay_numbers(cv2.cvtColor(warped_image,cv2.COLOR_GRAY2BGR), sudoku)
cv2.imshow("final", img2)

unwarped = warp_back(imgfinal, corner_of_grid, img2)
warpback = replace_black_pixels(img2, unwarped)
cv2.imwrite("5_unwarped.jpg", warpback)
cv2.waitKey(0)
sys.exit()
'''processing all the box in boxes them stcking them and displaying them'''
processed_rows = []
processed_row = []
for i in range(1,82):
    processed_row.append(processed_boxes[i-1])
    if i%9 == 0:
        processed_rows.append(np.hstack(processed_row))
        processed_row = []
# final image comabing all rows
final_image = np.vstack(processed_rows)
cv2.imshow("final", final_image)
cv2.waitKey(0)
cv2.destroyAllWindows()

'''returing sudoku with boxes'''
# sudoku = recognize_digits(processed_boxes)
# print("Sudoku Grid:\n", sudoku)

'''processing boxes them guessing the no.'''
import tensorflow as tf
model = tf.keras.models.load_model('best_model.h5')
# predictions = model.predict(processed_boxes[0])
for i in range(80):
        box = processed_boxes[i]
        cv2.imshow("warpbefore_prespective", box)

        #         # _, binary_image = cv2.threshold(box, 128, 255, cv2.THRESH_BINARY_INV)
#         # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
#         # boldened_text = cv2.dilate(binary_image, kernel, iterations=1)
#         # boldened_text = cv2.bitwise_not(boldened_text)
        box = cv2.resize(box, (28,28))
        img_for_model = np.array([box]) #np.invert(np.array([box]))
        prediction = model.predict(img_for_model)
        probabilityValue = np.amax(prediction)
        guess = np.argmax(prediction)
        if probabilityValue > 0.8:
                # print("the Value is: " + str(prediction) + "-> "+ str(guess))
                print(str(prediction) + "->" + str(guess))
                cv2.imshow("warp_prespective", box)
                cv2.waitKey(0)


        # else:
        #         print("The box is empty having probability: "+str(guess))
        #         cv2.imshow("warp_prespective", box)
        #         cv2.waitKey(0)
# for box in boxes:
'''todo'''
# box = cv2.resize(box, (28,28))
# img_for_model = np.invert(np.array([box]))
# prediction = model.predict(img_for_model)
# probabilityValue = np.amax(prediction)
# if probabilityValue > 0.8:
#         print("the Value is: " + str(np.argmax(prediction)))
#         cv2.imshow("warp_prespective", box)
#         cv2.waitKey(0)
# else:
#         print("The box is empty having probability: "+str(prediction))
#         cv2.imshow("warp_prespective", box)
#         cv2.waitKey(0)

