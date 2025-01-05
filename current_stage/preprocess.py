# from time import sleep
# import cv2
# import numpy as np
# import pytesseract as pyt
import cv2

from devfunc import *
# import tensorflow as tf
import sys

cap = cv2.VideoCapture(0)
while True:
        ret, frame = cap.read()
        cv2.imshow("de", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            break
ij = 0
while ij < 100:
        img1 = pic(cap)
        img2, res2, mask = process1(img1)
        best_cnt, img3 = process2(img2)
        mask = draw_cnt(best_cnt, mask)
        bit_wise_and = cv2.bitwise_and(img2, mask)
        point_on_pic = point(bit_wise_and)
        bm, b, flag = centroid(point_on_pic, img1)
        ij = ij+1
        if flag:
                break
        if ij > 98:
                print("ERROR_BECAUSE_OF_USER: Could Not Right Contour, Program Terminated!!!!!!!!!")
                sys.exit()
print("yes finallly")
warped_image = warp(bm, res2)
cv2.imshow("warp", warped_image)
cv2.waitKey(0)
warped_image = cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY)
boxes = splitBoxes(warped_image)
print("Succesfull got "+str(len(boxes))+" boxes!!!")

# model = tf.keras.models.load_model('handwrittenRecognition.keras')
# for i in range(18):
#         box = boxes[i]
#         # _, binary_image = cv2.threshold(box, 128, 255, cv2.THRESH_BINARY_INV)
#         # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
#         # boldened_text = cv2.dilate(binary_image, kernel, iterations=1)
#         # boldened_text = cv2.bitwise_not(boldened_text)
#         box = cv2.resize(box, (28,28))
#         img_for_model = np.invert(np.array([box]))
#         prediction = model.predict(img_for_model)
#         probabilityValue = np.amax(prediction)
#         if probabilityValue > 0.8:
#                 print("the Value is: " + str(prediction))
#                 cv2.imshow("warp_prespective", box)
#                 cv2.waitKey(0)
#         else:
#                 print("The box is empty having probability: "+str(prediction))
#                 cv2.imshow("warp_prespective", box)
#                 cv2.waitKey(0)
# for box in boxes:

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


# cv2.destroyAllWindows()
# cap.release()
