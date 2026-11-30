# Автор коду - Скицко Руслан Сергійович, гр. 642П, вар. 20
# Лабораторна робота 14 ШТУЧНІ НЕЙРОННІ МЕРЕЖІ
#**************************************************

print('Робота 14.6 "Візуалізація символів із бази даних OCR"')
print('Виконав: ст. гр. 642П Скицко Руслан Сергійович, вар. 20')
print('*********************************************')
# Підпис вікна OpenCV (латиницею: заголовки вікон highgui не підтримують кирилицю)
SIGN = ' | Skytsko Ruslan Serhiiovych, 642P, var. 20'

import os
import sys

import cv2
import numpy as np

# Define the input file 
input_file = 'letter.data' 

# Define the visualization parameters 
img_resize_factor = 12
start = 6
end = -1
height, width = 16, 8

# Iterate until the user presses the Esc key
with open(input_file, 'r') as f:
    for line in f.readlines():
        # Read the data
        data = np.array([255 * float(x) for x in line.split('\t')[start:end]])

        # Reshape the data into a 2D image
        img = np.reshape(data, (height, width))

        # Scale the image
        img_scaled = cv2.resize(img, None, fx=img_resize_factor,
                                fy=img_resize_factor)

        # Display the image
        cv2.imshow('Image', img_scaled)
        cv2.setWindowTitle('Image', 'Image' + SIGN)

        # Check if the user pressed the Esc key
        c = cv2.waitKey()
        if c == 27:
            break
