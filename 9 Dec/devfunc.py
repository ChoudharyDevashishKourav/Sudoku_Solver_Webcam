from ftplib import print_line
# from scipy.spatial import distance
import cv2
import pytesseract as pyt
from time import sleep
import numpy as np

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
# def contour4(img):
#     contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_L1)
#     contour_image = img.copy()
#     contour_image = cv2.cvtColor(contour_image, cv2.COLOR_GRAY2BGR)
#     cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
#     cv2.imshow("ccomp", contour_image)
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

def pic():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        cv2.imshow("window", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return frame
def process1cc(img):
    # Step 1: Reduce noise while preserving edges
    img = cv2.GaussianBlur(img, (3, 3), 0)  # Smaller kernel for finer details

    # Step 2: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 3: Apply top-hat transformation to highlight thin lines
    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))  # Smaller kernel
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)

    # Step 4: Enhance contrast using normalization
    div = np.float32(gray) / (cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel_tophat) + 1e-5)
    res = np.uint8(cv2.normalize(div, div, 0, 255, cv2.NORM_MINMAX))

    # Combine the normalized image with the top-hat result for better detail
    enhanced = cv2.addWeighted(res, 0.7, tophat, 0.3, 0)

    # Step 5: Prepare a mask for further processing if needed
    mask = np.zeros_like(gray, np.uint8)

    # Step 5: Threshold to make dark areas pitch black
    _, pitch_black = cv2.threshold(res, 250, 255, cv2.THRESH_TOZERO)  # Adjust the threshold (e.g., 50) as needed

    # Display the result for debugging
    cv2.imshow("Enhanced Thin Line Detection", pitch_black)
    cv2.waitKey(100)

    return pitch_black, mask

def process1ccc(img):
    # Step 1: Reduce noise while preserving edges
    img = cv2.GaussianBlur(img, (3, 3), 0)  # Slightly smaller kernel for finer details

    # Step 2: Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Step 3: Use Sobel or Canny edge detection to find edges/lines
    edges = cv2.Canny(gray, 1, 100)  # Edge detection, can tune the thresholds

    # Step 4: Create a mask to darken only the thin lines
    mask = cv2.bitwise_and(gray, gray, mask=edges)  # Apply the edge mask on the grayscale image

    # Step 5: Darken the lines (by subtracting from the original image)
    darkened_lines = cv2.subtract(gray, mask)  # Subtract mask to darken the lines

    # Step 6: Enhance the image contrast (optional, to improve the visibility of darkened lines)
    darkened_lines = cv2.normalize(darkened_lines, None, 0, 255, cv2.NORM_MINMAX)

    # Step 7: Display the result
    cv2.imshow("Darkened Thin Lines", darkened_lines)
    cv2.waitKey(100)

    return darkened_lines, mask


def process1(img):
    img = cv2.GaussianBlur(img, (1,1), 0) #Reduces noise and smooths the image.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #Converts the image to grayscale for easier processing
    mask = np.zeros((gray.shape), np.uint8)
    kernel1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)) # creates an elliptical kernel (matrix) used for the morphological operation
    close = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,kernel1) # Performs morphological closing on the grayscale image.-> Closing (dilation followed by erosion) removes small holes or gaps in bright areas, making the grid lines more solid
    div = np.float32(gray)/(close)
# Divides the original grayscale image by the result of the closing operation.
# This enhances contrast by suppressing large uniform regions and highlighting fine details, like grid lines.
    res = np.uint8(cv2.normalize(div,div,0,255,cv2.NORM_MINMAX)) #Converts the float values back to unsigned 8-bit integers for further processing
    cv2.imshow("Process 1", res)
    cv2.waitKey(100)
    return res, mask


# YouTube stack overflow https://www.youtube.com/watch?v=B2NEOJ9LFEA
def process2(image):
    '''This function identifies and extracts the largest contour (potentially the Sudoku grid) from an image using adaptive thresholding and contour analysis.'''
    mean_thresh = cv2.adaptiveThreshold(image, 255, 0, 1, 33, 2)
    # # mean-thresh se noise remove karraha yhe
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))  # Adjust size as needed
    # mean_thresh = cv2.morphologyEx(mean_thresh, cv2.MORPH_OPEN, kernel)

    # mean_thresh, is a binary image where regions of interest are highlighted based on local pixel intensity
    # cv2.imshow("mean_thres for value: before", mean_thresh)
    # mean_thresh = cv2.morphologyEx(mean_thresh, cv2.MORPH_CLOSE, kernel)

    # kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))  # Small dilation
    # mean_thresh = cv2.morphologyEx(mean_thresh, cv2.MORPH_DILATE, kernel_dilate)
    """this is the process2 imshow"""
    # cv2.imshow("mean_thres for value: after", mean_thresh)
    # cv2.waitKey(15)

    #testing morphology
    # image_new = cv2.resize(image, (400,250))
    # m1 = cv2.adaptiveThreshold(image_new, 255, 0, 1, 33, 2)#ORIGINAL
    # m2 = cv2.adaptiveThreshold(image_new, 255, 0, 1, 31, 2)
    # m3 = cv2.adaptiveThreshold(image_new, 255, 0, 1, 21, 2)
    # m4 = cv2.adaptiveThreshold(image_new, 255, 0, 1, 11, 2)
    # m5 = cv2.adaptiveThreshold(image_new, 255, 0, 1, 3, 2)
    #
    # m = np.hstack((m1,m2,m3,m4,m5))
    # cv2.imshow("mean_thres", m)
    # cv2.waitKey(10)

    # continue
    contour, hier = cv2.findContours(mean_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    max_area = 0
    best_cnt = None
    for cnt in contour:
        area = cv2.contourArea(cnt)
        if area > 100000:
            if area > max_area:
                max_area = area
                best_cnt = cnt
    return best_cnt, mean_thresh
def ver_lineORIGINAL(res):

        # adding gpts
        res = cv2.equalizeHist(res)  # If res is grayscale
        cv2.imshow("contract", res)
        kernelx = cv2.getStructuringElement(cv2.MORPH_RECT,(2,10))

        dx = cv2.Sobel(res,cv2.CV_16S,1,0)
        dx = cv2.convertScaleAbs(dx)
        cv2.normalize(dx,dx,0,255,cv2.NORM_MINMAX)
        ret,close = cv2.threshold(dx,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        cv2.imshow("ver_pro_img", close)
        close = cv2.morphologyEx(close,cv2.MORPH_DILATE,kernelx,iterations = 1)
        cv2.imshow("ver_pro_img_dialte", close)

        contour, hier = cv2.findContours(close,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contour:
            x,y,w,h = cv2.boundingRect(cnt)
            if h/w > 5:
                cv2.drawContours(close,[cnt],0,255,-1)
            else:
                cv2.drawContours(close,[cnt],0,0,-1)
        close = cv2.morphologyEx(close,cv2.MORPH_CLOSE,None,iterations = 2)
        closex = close.copy()
        cv2.imshow("ver", close)
        return closex


def ver_line(res):
    # Preprocessing
    kernelx = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))

    # Sobel Edge Detection
    dx = cv2.Sobel(res, cv2.CV_16S, 1, 0, ksize=3)
    dx = cv2.convertScaleAbs(dx)
    cv2.normalize(dx, dx, 0, 255, cv2.NORM_MINMAX)

    # Step 1: Apply adaptive histogram equalization to enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(dx)

    # Thresholding
    ret, close = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Dilation for connectivity
    close = cv2.morphologyEx(close, cv2.MORPH_DILATE, kernelx, iterations=1)

    # Contour Filtering
    contours, hier = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h / w > 3:  # Adjust the aspect ratio threshold
            cv2.drawContours(close, [cnt], 0, 255, -1)
        else:
            cv2.drawContours(close, [cnt], 0, 0, -1)

    # Morphological Closing
    close = cv2.morphologyEx(close, cv2.MORPH_CLOSE, None, iterations=2)

    cv2.imshow("ver", close)
    return close


def hor_line(res):
    kernely = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))

    dy = cv2.Sobel(res, cv2.CV_16S, 0, 2)
    dy = cv2.convertScaleAbs(dy)
    cv2.normalize(dy, dy, 0, 255, cv2.NORM_MINMAX)

    # Step 1: Apply adaptive histogram equalization to enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(dy)

    ret, close = cv2.threshold(dy, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imshow("hor_pro_img", close)

    close = cv2.morphologyEx(close, cv2.MORPH_DILATE, kernely)
    cv2.imshow("hor_pro_img_dialte", close)
    contour, hier = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contour:
        x, y, w, h = cv2.boundingRect(cnt)
        if w / h > 5:
            cv2.drawContours(close, [cnt], 0, 255, -1)
        else:
            cv2.drawContours(close, [cnt], 0, 0, -1)

    close = cv2.morphologyEx(close, cv2.MORPH_CLOSE, kernely, iterations=1)
    closey = close.copy()
    cv2.imshow("hori", close)
    cv2.waitKey(0)
    return closey
def point(img):
    res = cv2.bitwise_and(ver_line(img), hor_line(img))
    cv2.imshow("point", res)
    cv2.waitKey(0)
    return res
def centeroid(res,img):
    contour, hier = cv2.findContours(res, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for cnt in contour:
        mom = cv2.moments(cnt)
        area = cv2.contourArea(cnt)
        if area > 20 and area < 100 :
            x, y = int(mom['m10'] / mom['m00']), int(mom['m01'] / mom['m00'])
            cv2.circle(img, (x, y), 4, (0, 255, 0), -1)
            print_line("area: "+ str(area) +"from area("+str(x)+","+str(y)+")")
            centroids.append((x, y))

    """cleaning out points"""
    # Remove duplicates (group nearby points)
    cleaned_points = []
    # for point in centroids:
    #     if not any(distance.euclidean(point, existing) < 10 for existing in cleaned_points):
    #         cleaned_points.append(point)
    # Sort points into rows and columns
    cleaned_points = np.array(centroids)
    sorted_x = np.sort(cleaned_points[:, 0])  # Sort by x-coordinates
    sorted_y = np.sort(cleaned_points[:, 1])  # Sort by y-coordinates

    # Group points into a grid
    grid_points = []
    for y in sorted_y:
        row = []
        for x in sorted_x:
            # Check if a point exists near this x, y
            for point in cleaned_points:
                if abs(point[0] - x) < 10 and abs(point[1] - y) < 10:
                    row.append((x, y))
                    break
        if row:
            grid_points.append(row)
    print(grid_points)
    return img















