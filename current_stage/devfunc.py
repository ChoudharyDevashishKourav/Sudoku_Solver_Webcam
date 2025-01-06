import cv2
# import pytesseract as pyt
import numpy as np
def pic(cap):
    ret, frame = cap.read()
    return frame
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
    res2BGR = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
    # cv2.imshow("Process 1", res)
    return res, res2BGR, mask
def process2(image):
    # YouTube stack overflow https://www.youtube.com/watch?v=B2NEOJ9LFEA
    '''This function identifies and extracts the largest contour (potentially the Sudoku grid) from an image using adaptive thresholding and contour analysis.'''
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
    return best_cnt, mean_thresh
def ver_line(res):
    # Preprocessing
    kernelx = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))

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
        if h / w > 4:  # Adjust the aspect ratio threshold
            cv2.drawContours(close, [cnt], 0, 255, -1)
        else:
            cv2.drawContours(close, [cnt], 0, 0, -1)

    # Morphological Closing
    close = cv2.morphologyEx(close, cv2.MORPH_CLOSE, None, iterations=2)

    # cv2.imshow("ver", close)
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
    # cv2.imshow("hor_pro_img", close)

    close = cv2.morphologyEx(close, cv2.MORPH_DILATE, kernely)
    # cv2.imshow("hor_pro_img_dialte", close)
    contour, hier = cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contour:
        x, y, w, h = cv2.boundingRect(cnt)
        if w / h > 5:
            cv2.drawContours(close, [cnt], 0, 255, -1)
        else:
            cv2.drawContours(close, [cnt], 0, 0, -1)

    close = cv2.morphologyEx(close, cv2.MORPH_CLOSE, kernely, iterations=1)
    closey = close.copy()
    # cv2.imshow("hori", close)
    return closey
def draw_cnt(best_cnt, mask):
    if best_cnt is not None and len(best_cnt) > 0:
        cv2.drawContours(mask, [best_cnt], -1, 255, -1)
    else:
        print("Invalid contour: best_cnt is empty or None")
    return mask
def hv_overlap(img):
    ovlap_co_img = cv2.bitwise_and(ver_line(img), hor_line(img))
    cv2.imshow("point", ovlap_co_img)
    # cv2.waitKey(0)
    return ovlap_co_img
def centroid(ovlap_co_img, img):
    contour, hier = cv2.findContours(ovlap_co_img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for cnt in contour:
        mom = cv2.moments(cnt)
        if cv2.contourArea(cnt) > 12:
            x, y = int(mom['m10'] / mom['m00']), int(mom['m01'] / mom['m00'])
            cv2.circle(img, (x, y), 2, (0, 255, 0), -1)
            centroids.append((x, y))
    # cv2.imshow("points", img)
    # cv2.waitKey(50)

    if len(centroids) > 100:
        centroids = np.array(centroids, dtype=np.float32)
        # c = centroids.reshape((100, 2))
        # c2 = c[np.argsort(c[:, 1])]

        # b = np.vstack([c2[i * 10:(i + 1) * 10][np.argsort(c2[i * 10:(i + 1) * 10, 0])] for i in range(10)])
        # bm = b.reshape((10, 10, 2))
        print("########################3finally got more than 100 point############################")
        return centroids, True
    else:
        print(f"Expected 100 centroids, but got {len(centroids)}")
        return centroids, False
def arrange_and_filter(points, row_threshold=10, col_threshold=10, min_points_in_row=7):
    """
    Arrange points row-wise and filter out unwanted lines.

    Args:
    - points: List of (x, y) points.
    - row_threshold: Distance threshold to group rows based on y-coordinates.
    - col_threshold: Distance threshold to group columns within a row.
    - min_points_in_row: Minimum number of points required for a valid row.

    Returns:
    - filtered_points: List of points organized into rows.
    - grid: A 2D numpy array representing the grid of points.
    """
    points = np.array(points)

    # Step 1: Sort points by y-coordinate to identify rows
    points = points[points[:, 1].argsort()]  # Sort by y-coordinate
    rows = []
    current_row = [points[0]]

    for i in range(1, len(points)):
        if abs(points[i, 1] - current_row[-1][1]) < row_threshold:
            current_row.append(points[i])
        else:
            rows.append(np.array(current_row))
            current_row = [points[i]]
    rows.append(np.array(current_row))  # Add the last row

    # Step 2: Filter rows with fewer points
    filtered_rows = []
    for row in rows:
        if len(row) >= min_points_in_row:
            # Sort points by x-coordinate within the row
            row = row[row[:, 0].argsort()]

            # Group points with similar x-coordinates
            grouped_row = []
            current_group = [row[0]]

            for j in range(1, len(row)):
                if abs(row[j, 0] - current_group[-1][0]) < col_threshold:
                    current_group.append(row[j])
                else:
                    # Add the centroid of the current group to the grouped row
                    grouped_row.append(np.mean(current_group, axis=0))
                    current_group = [row[j]]

            # Add the last group
            grouped_row.append(np.mean(current_group, axis=0))
            filtered_rows.append(np.array(grouped_row))

    # Step 3: Remove rows with fewer than `min_points_in_row`
    filtered_rows = [row for row in filtered_rows if len(row) >= min_points_in_row]

    # Combine rows back into a single array
    filtered_points = np.vstack(filtered_rows)

    # Step 4: corner of sudoku
    corner_of_grid = [filtered_rows[0][0],filtered_rows[0][-1],filtered_rows[-1][0],filtered_rows[-1][-1]]


    return filtered_points, filtered_rows, corner_of_grid
def draw_grid_on_image( grid, image, radius=5, thickness=-1):
    """
    Draws a grid of points on an image.

    Args:
    - image: The input image.
    - grid: A 2D numpy array representing the grid of points.
    - color: Color of the points (default: green).
    - radius: Radius of the circles (default: 5).
    - thickness: Thickness of the circles (-1 fills the circle).
    """
    colors = [(0, 0, 255), (255, 0, 0)]
    button = 0
    for row in grid:
        button += 1
        if button%2 == 0:
            color = colors[0]
        else:
            color = colors[1]
        for point in row:
            x, y = int(point[0]), int(point[1])
            cv2.circle(image, (x, y), radius, color, thickness)
    return image
# def mean(arr):
#     pos = np.array(arr[0])
#     ytm = np.mean(pos[:, 1])
#     pos = np.array(arr[-1])
#     ybm = np.mean(pos[:, 1])
#     first_x_coordinates = [row[0][0] for row in arr if len(row) > 0]
#     xlm = np.mean(first_x_coordinates)
#     last_x_coordinates = [row[-1][0] for row in arr if len(row) > 0]
#     xrm = np.mean(last_x_coordinates)
#
#     return int(x1),int(x2),int(y1),int(y2)
def warp(corners, res2BGR):
    src = np.array(corners, np.float32)
    dst = np.array([[0, 0], [450, 0], [0, 450], [450, 450]], np.float32)
    retval = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(res2BGR, retval, (450, 450))
    return warped
def splitBoxes(img):
    rows = np.vsplit(img,9)
    boxes=[]
    for r in rows:
        cols= np.hsplit(r,9)
        for box in cols:
            boxes.append(box)
    boxes = np.array(boxes)
    return boxes
def preprocess_box(box):
    """
    Preprocess a single Sudoku grid box to remove noise and enhance digit visibility.

    Args:
    - box: Input image of the grid box (grayscale).

    Returns:
    - preprocessed_box: Processed image of the box.
    """
    # Step 1: Crop to remove boundaries
    cropped_box = box[5:45, 5:45]

    # Step 2: Thresholding
    thresh_box = cv2.adaptiveThreshold(
        cropped_box, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    # Step 3: Contour Analysis (Keep Largest Component)
    contours, _ = cv2.findContours(thresh_box, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(thresh_box)
    if contours:
        # Find the largest contour by area
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)

    # Step 4: Mask and Extract Digit
    digit = cv2.bitwise_and(thresh_box, mask)

    # Step 5: Resize and Normalize
    digit = cv2.resize(digit, (42, 42))  # Resize to standard size for OCR
    digit = cv2.copyMakeBorder(digit, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)  # Add padding

    return digit
def dev_contour(img):
    # Step 2: Threshold the image
    # ret, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    thresh_box = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    cv2.imshow('binary in countojr dev', thresh_box)

    # Step 3: Find contours
    contours, hierarchy = cv2.findContours(thresh_box, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_KCOS)

    # Step 4: Draw contours on a blank image
    contour_image = np.zeros_like(img)  # Create a blank image (same size as input)
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)  # Draw all contours in green

    # Step 5: Display the result
    cv2.imshow('Contours', contour_image)



# Recognise points
import pytesseract
def recognize_digits(cells):
    """
    Recognizes digits in each cell using OCR.

    Args:
    - cells: List of 81 cell images.

    Returns:
    - sudoku_grid: 9x9 numpy array with recognized digits (0 for empty cells).
    """
    sudoku_grid = np.zeros((9, 9), dtype=int)
    for i, cell in enumerate(cells):
        # Preprocess the cell
        _, binary = cv2.threshold(cell, 128, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Extract the digit using OCR
        text = pytesseract.image_to_string(binary, config='--psm 10 digits')
        digit = int(text.strip()) if text.strip().isdigit() else 0

        # Map to grid
        row, col = divmod(i, 9)
        sudoku_grid[row, col] = digit
    return sudoku_grid

# sort and remove points
from scipy.spatial.distance import cdist
def process_points(points, grid_size=9, proximity_threshold=10):
    """
    Processes unordered points to form a structured grid.

    Args:
    - points: Numpy array of (x, y) coordinates.
    - grid_size: Expected number of rows and columns in the grid.
    - proximity_threshold: Distance threshold to cluster nearby points.

    Returns:
    - grid: A structured (grid_size x grid_size) numpy array of points.
    """
    # Step 1: Cluster nearby points
    points = np.array(points)
    pairwise_distances = cdist(points, points)
    close_indices = np.argwhere(pairwise_distances < proximity_threshold)

    merged_points = []
    visited = set()
    for i, j in close_indices:
        if i not in visited and j not in visited:
            cluster = points[np.where(pairwise_distances[i] < proximity_threshold)]
            merged_points.append(np.mean(cluster, axis=0))
            visited.update(np.where(pairwise_distances[i] < proximity_threshold)[0])
    points = np.array(merged_points)

    # Step 2: Sort points into rows
    points = points[points[:, 1].argsort()]  # Sort by y-coordinate
    rows = []
    row_threshold = np.mean(np.diff(np.sort(points[:, 1]))) / 2  # Row grouping threshold
    current_row = [points[0]]

    for i in range(1, len(points)):
        if abs(points[i, 1] - current_row[-1][1]) < row_threshold:
            current_row.append(points[i])
        else:
            rows.append(np.array(current_row))
            current_row = [points[i]]
    rows.append(np.array(current_row))  # Add the last row

    # Step 3: Sort within rows and validate
    grid = []
    for row in rows:
        if len(row) >= grid_size:  # Ignore rows with insufficient points
            sorted_row = row[row[:, 0].argsort()]  # Sort by x-coordinate
            grid.append(sorted_row[:grid_size])  # Keep only the first `grid_size` points

    if len(grid) >= grid_size:
        grid = np.array(grid[:grid_size])  # Keep only the first `grid_size` rows
    else:
        raise ValueError("Insufficient points to form a grid")

    return grid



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
