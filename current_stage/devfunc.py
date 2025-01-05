import cv2
# import pytesseract as pyt
from time import sleep
import numpy as np
# YouTube stack overflow https://www.youtube.com/watch?v=B2NEOJ9LFEA
def pic(cap):
    ret, frame = cap.read()
    return frame
def process1(img):
    img = cv2.GaussianBlur(img, (5,5), 0)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((gray.shape), np.uint8)
    kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    close = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,kernel1)
    div = np.float32(gray)/(close)
    res = np.uint8(cv2.normalize(div,div,0,255,cv2.NORM_MINMAX))
    res2 = cv2.cvtColor(res,cv2.COLOR_GRAY2BGR)
    return res, res2, mask
def process2(image):
    mean_thresh = cv2.adaptiveThreshold(image, 255, 0, 1, 33, 2)
    contour, hier = cv2.findContours(mean_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    max_area = 0
    best_cnt = None
    for cnt in contour:
        area = cv2.contourArea(cnt)
        if area > 100000:
            if area > max_area:
                max_area = area
                best_cnt = cnt
    return best_cnt , mean_thresh
def ver_line(res):
        kernelx = cv2.getStructuringElement(cv2.MORPH_RECT,(2,10))

        dx = cv2.Sobel(res,cv2.CV_16S,1,0)
        dx = cv2.convertScaleAbs(dx)
        cv2.normalize(dx,dx,0,255,cv2.NORM_MINMAX)
        ret,close = cv2.threshold(dx,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        close = cv2.morphologyEx(close,cv2.MORPH_DILATE,kernelx,iterations = 1)
        contour, hier = cv2.findContours(close,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contour:
            x,y,w,h = cv2.boundingRect(cnt)
            if h/w > 5:
                cv2.drawContours(close,[cnt],0,255,-1)
            else:
                cv2.drawContours(close,[cnt],0,0,-1)
        close = cv2.morphologyEx(close,cv2.MORPH_CLOSE,None,iterations = 2)
        closex = close.copy()
        return closex
def hor_line(res):
    kernely = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dy = cv2.Sobel(res, cv2.CV_16S, 0, 2)
    dy = cv2.convertScaleAbs(dy)
    cv2.normalize(dy, dy, 0, 255, cv2.NORM_MINMAX)
    ret, close = cv2.threshold(dy, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    close = cv2.morphologyEx(close, cv2.MORPH_DILATE, kernely)

    contour, hier = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contour:
        x, y, w, h = cv2.boundingRect(cnt)
        if w / h > 5:
            cv2.drawContours(close, [cnt], 0, 255, -1)
        else:
            cv2.drawContours(close, [cnt], 0, 0, -1)

    close = cv2.morphologyEx(close, cv2.MORPH_CLOSE, kernely, iterations=1)
    closey = close.copy()
    return closey
def draw_cnt(best_cnt, mask):
    if best_cnt is not None and len(best_cnt) > 0:
        cv2.drawContours(mask, [best_cnt], -1, 255, -1)
        cv2.drawContours(mask, [best_cnt], -1, 255, -1)
    else:
        print("Invalid contour: best_cnt is empty or None")
    return mask

def point(img):
    res = cv2.bitwise_and(ver_line(img), hor_line(img))
    return res
def centroid(res, img):
    contour, hier = cv2.findContours(res, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for cnt in contour:
        mom = cv2.moments(cnt)
        if cv2.contourArea(cnt) > 25:
            x, y = int(mom['m10'] / mom['m00']), int(mom['m01'] / mom['m00'])
            cv2.circle(img, (x, y), 4, (0, 255, 0), -1)
            centroids.append((x, y))
    cv2.imshow("points", img)
    cv2.waitKey(50)

    if len(centroids) == 100:
        centroids = np.array(centroids, dtype=np.float32)
        c = centroids.reshape((100, 2))
        c2 = c[np.argsort(c[:, 1])]

        b = np.vstack([c2[i * 10:(i + 1) * 10][np.argsort(c2[i * 10:(i + 1) * 10, 0])] for i in range(10)])
        bm = b.reshape((10, 10, 2))
        print("########################3finally got 100 point############################")
        return bm, b, True
    else:
        print(f"Expected 100 centroids, but got {len(centroids)}")
        return centroids,0, False
def warp(bm, res2):
    src = np.array([bm[0][0], bm[0][9], bm[9][0], bm[9][9]], np.float32)
    dst = np.array([[0, 0], [450, 0], [0, 450], [450, 450]], np.float32)
    retval = cv2.getPerspectiveTransform(src, dst)
    warp = cv2.warpPerspective(res2, retval, (450, 450))
    return warp
def splitBoxes(img):
    rows = np.vsplit(img,9)
    boxes=[]
    for r in rows:
        cols= np.hsplit(r,9)
        for box in cols:
            boxes.append(box)
    return boxes

















def thick_font(img):
    image = cv2.bitwise_not(img)
    kernel = np.ones((2,2), np.uint8)
    image = cv2.dilate(image, kernel, iterations=1)
    image = cv2.bitwise_not(image)
    return image
def noise_removal(image):
    kernel = np.ones((1,1), np.uint8)
    image = cv2.dilate(image, kernel, iterations=1)
    kernel = np.ones((1, 1), np.uint8)
    image = cv2.erode(image, kernel, iterations=1)
    image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    image = cv2.medianBlur(image,3)
    return image
def go_through_threshing(img):
    # reading image and convert into grayscale
    # img = cv2.imread(img)
    gray = img#cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # list for storing images
    images = []
    for i in range(18):
        thresh_value = 60 + (i*10)
        thresh, bnw = cv2.threshold(gray, thresh_value, 150, cv2.THRESH_BINARY)
        bnw = cv2.GaussianBlur(bnw, (5, 5), 0)
        bnw = cv2.resize(bnw, (300,300))
        images.append(bnw)
        # s = "Thresh = " + str(thresh_value) + "max: " + str(n)
        # cv2.imshow(s,bnw)
        # cv2.waitKey(500)
        # cv2.destroyAllWindows()
    row1 = np.hstack((images[0], images[3], images[6], images[9], images[12], images[15]))
    row2 = np.hstack((images[1], images[4], images[7], images[10], images[13], images[16]))
    row3 = np.hstack((images[2], images[5], images[8], images[11], images[14], images[17]))

    grid = np.vstack((row1,row2,row3))
    cv2.imshow("go_through_threshing", grid)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return images[4]

def gpt(img):
    # Load the image in grayscale
    image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply Adaptive Mean Thresholding
    mean_thresh = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                        cv2.THRESH_BINARY, 11, 2)

    # Apply Adaptive Gaussian Thresholding
    gaussian_thresh = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 11, 2)

    # Display the results
    # cv2.imshow("Original", image)
    cv2.imshow("Mean Thresholding", mean_thresh)
    # cv2.imshow("Gaussian Thresholding", gaussian_thresh)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return mean_thresh

def contour1(img):
    contours, hierarchy = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_image = img.copy()
    contour_image = cv2.cvtColor(contour_image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
    cv2.imshow("external", contour_image)
    return contours
def contour2(img):
    contours, hierarchy = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_L1)
    contour_image = img.copy()
    contour_image = cv2.cvtColor(contour_image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
    cv2.imshow("list", contour_image)
def contour3(img):
    contours, hierarchy = cv2.findContours(img, cv2.RETR_TREE, cv2.CHAIN_APPROX_TC89_L1)
    contour_image = img.copy()
    contour_image = cv2.cvtColor(contour_image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
    cv2.imshow("tree", contour_image)
def contour4(img):
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1)
    contour_image = img.copy()
    contour_image = cv2.cvtColor(contour_image, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
    cv2.imshow("ccomp", contour_image)

def processing_files():
    image_file = "../OCR/ocr.jpg"
    go_through_threshing(image_file)

def biggestContour(contours):


    biggest = np.array([])
    max_area = 0
    for i in contours:
        area = cv2.contourArea(i)
        if area > 250:
            peri = cv2.arcLength(i, True)
            approx = cv2.approxPolyDP(i, 0.02 * peri, True)
            if area > max_area and len(approx) == 4:
                biggest = approx
                max_area = area
    return biggest,max_area
def bigGPTcontour(contours):
    # Find the largest contour by area
    largest_contour = max(contours, key=cv2.contourArea)
    # adding gpt suggestion
    contour_area = cv2.contourArea(largest_contour)
    if contour_area < 5000:  # Adjust based on your image resolution
        print("Largest contour is too small.")
    else:
        # Proceed with approximation
        # Approximate the contour to a polygon
        epsilon = 0.005 * cv2.arcLength(largest_contour, True)  # Adjust the epsilon value as needed
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)



    # Check if the approximated contour has 4 points (a quadrilateral)
    if len(approx) == 4:
        # Extract the corner points
        corners = approx.reshape(4, 2)  # Flatten to (4, 2)

        ordered_corners = reorder(corners)
        return ordered_corners
    else: print("gpt contour not work else consign")
