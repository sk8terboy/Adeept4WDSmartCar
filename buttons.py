#!/usr/bin/env/python
# File name   : buttons.py
# Author      : Mickael Le Gentil
# Date        : 2026/02/05
import time
import board
import busio
from adafruit_bus_device.i2c_device import I2CDevice

i2c = busio.I2C(board.SCL, board.SDA)
# ADS7830 adress 0x48
device = I2CDevice(i2c, 0x48)

#Define the ADC channel and command.
cmd = 0x84
channel = 2
control_byte = cmd | (((channel << 2 | channel >> 1) & 0x07) << 4)

if __name__ == "__main__":
    buffer = [1]
    while True:
        device.write_then_readinto(bytes([control_byte]), buffer)
        adcValue = buffer[0]
        print(str(adcValue))

        if adcValue < 10:
             print("Key Left")
        elif adcValue < 50:
             print("Key Up")
        elif adcValue < 100:
             print("Key Down")
        elif adcValue < 150:
             print("Key Right")
        elif adcValue < 200:
             print("Key Enter")
        else:
             print("No button")

        time.sleep(2)
