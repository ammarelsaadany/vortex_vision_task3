import cv2
import numpy as np


def detect_coral_health(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Image not found.")
        return

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 50, 255])

    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 60])

    lower_red1 = np.array([0, 70, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 100])
    upper_red2 = np.array([180, 255, 255])

    mask_bleached = cv2.inRange(hsv, lower_white, upper_white)
    mask_dead = cv2.inRange(hsv, lower_black, upper_black)

    mask_recovered1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_recovered2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_recovered = cv2.bitwise_or(mask_recovered1, mask_recovered2)

    def draw_box(mask, color, label):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 900:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                cv2.putText(img, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    draw_box(mask_bleached, (0, 0, 255), "Bleached")

    draw_box(mask_dead, (0, 255, 255), "Dead/Damaged")

    draw_box(mask_recovered, (255, 0, 0), "Recovered")

    cv2.imshow("Task 3: Coral Health Analysis", img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


detect_coral_health("D:\Amar\computer vision/tasks_material_week1&2/tasks_material_week1&2\Task3\coral5.jpg")