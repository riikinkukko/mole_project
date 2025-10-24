from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import serial
import time
from pathlib import Path
import torch

datetime_now = datetime.now()
date = str(datetime_now.day) + '_' + str(datetime_now.month) + '_' + str(datetime_now.year)
print(date)
"""ArduinoSerial = serial.Serial('COM4', 9600)
time.sleep(2)
print(ArduinoSerial.readline())"""
namedir = input('Введите ФИО пациента')
try:
    os.mkdir(f'C:/Users/79536/Desktop/mole_project/code/photos/{namedir}')
except FileExistsError:
    i = 1
    while FileExistsError:
        os.mkdir(f'C:/Users/79536/Desktop/mole_project/code/photos/{namedir}{i}')
        i += 1
try:
    os.mkdir(f'C:/Users/79536/Desktop/mole_project/code/photos/{namedir}/{date}')
except FileExistsError:
    t = input('Укажите время')
    os.mkdir(f'C:/Users/79536/Desktop/mole_project/code/photos/{namedir}/{date}_{t}')
model = YOLO("C:/Users/79536/Desktop/mole_project/best_sklad.pt")
#for i in range(4):
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
success, img = cap.read()
results = model(img, save=True)
boxes = results[0].boxes.xyxy
boxes_new = boxes.numpy()

for box in range(len(boxes_new)):
    x1, y1, x2, y2 = int(boxes_new[box][0]), int(boxes_new[box][1]), int(boxes_new[box][2]), int(boxes_new[box][3])
    cropped_image = img[y1:y2, x1:x2]
    cv2.imwrite(f'C:/Users/79536/Desktop/mole_project/code/photos/{namedir}/{date}/cropped_image_{box+1}.jpg', cropped_image)

