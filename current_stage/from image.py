import cv2
import numpy as np

cap = cv2.VideoCapture(0)
while True:
        ret, frame = cap.read()
        cv2.imshow("de", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cv2.imwrite("sudoku01.png", frame)
            cv2.destroyAllWindows()
            break