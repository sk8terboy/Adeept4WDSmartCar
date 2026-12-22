#!/usr/bin/env/python
# File name   : buttons.py
# Author      : Mickael Le Gentil
# Date        : 2026/02/05
import time
import board
import busio
from ledsMatrix import CustomLedsMatrix
from adafruit_bus_device.i2c_device import I2CDevice
from adafruit_pca9685 import PCA9685
from adafruit_motor import motor
import random

i2c = busio.I2C(board.SCL, board.SDA)
# ADS7830 address 0x48
device = I2CDevice(i2c, 0x48)

#Define the ADC channel and command.
cmd = 0x84
channel = 2
control_byte = cmd | (((channel << 2 | channel >> 1) & 0x07) << 4)

MOTOR_M1_IN1 =  15      # Define the positive pole of M1
MOTOR_M1_IN2 =  14      # Define the negative pole of M1
MOTOR_M2_IN1 =  12      # Define the positive pole of M2
MOTOR_M2_IN2 =  13      # Define the negative pole of M2
MOTOR_M3_IN1 =  11      # Define the positive pole of M3
MOTOR_M3_IN2 =  10      # Define the negative pole of M3
MOTOR_M4_IN1 =  8       # Define the positive pole of M4
MOTOR_M4_IN2 =  9       # Define the negative pole of M4

def map(x,in_min,in_max,out_min,out_max):
  return (x - in_min)/(in_max - in_min) *(out_max - out_min) +out_min

i2c = busio.I2C(board.SCL, board.SDA)
pwm_motor = PCA9685(i2c, address=0x5f)
pwm_motor.frequency = 50

motor1 = motor.DCMotor(pwm_motor.channels[MOTOR_M1_IN1],pwm_motor.channels[MOTOR_M1_IN2] )
motor1.decay_mode = (motor.SLOW_DECAY)
motor2 = motor.DCMotor(pwm_motor.channels[MOTOR_M2_IN1],pwm_motor.channels[MOTOR_M2_IN2] )
motor2.decay_mode = (motor.SLOW_DECAY)
motor3 = motor.DCMotor(pwm_motor.channels[MOTOR_M3_IN1],pwm_motor.channels[MOTOR_M3_IN2] )
motor3.decay_mode = (motor.SLOW_DECAY)
motor4 = motor.DCMotor(pwm_motor.channels[MOTOR_M4_IN1],pwm_motor.channels[MOTOR_M4_IN2] )
motor4.decay_mode = (motor.SLOW_DECAY)

def Motor(channel,direction,motor_speed):
  if motor_speed > 100:
    motor_speed = 100
  elif motor_speed < 0:
    motor_speed = 0
  speed = map(motor_speed, 0, 100, 0, 1.0)
  if direction == 1:
    speed = -speed

  if channel == 1:
    motor1.throttle = speed
  elif channel == 2:
    motor2.throttle = speed
  elif channel == 3:
    motor3.throttle = speed
  elif channel == 4:
    motor4.throttle = speed

def motorStop():#Motor stops
    motor1.throttle = 0
    motor2.throttle = 0
    motor3.throttle = 0
    motor4.throttle = 0

def destroy():
  motorStop()
  pwm_motor.deinit()

def moveRobot(buttonAdcValue):
    speed = 50

    if buttonAdcValue < 10:
        print("Turn left")
        Motor(1, -1, speed)
        Motor(2, -1, speed)
        Motor(3, 1, speed)
        Motor(4, 1, speed)
        time.sleep(0.75)
        motorStop()
    elif buttonAdcValue < 50:
        print("Go forward")
        Motor(1, 1, speed)
        Motor(2, 1, speed)
        Motor(3, 1, speed)
        Motor(4, 1, speed)
        time.sleep(0.75)
        motorStop()
    elif buttonAdcValue < 100:
        print("Go backward")
        Motor(1, -1, speed)
        Motor(2, -1, speed)
        Motor(3, -1, speed)
        Motor(4, -1, speed)
        time.sleep(0.75)
        motorStop()
    elif buttonAdcValue < 150:
        print("Turn right")
        Motor(1, 1, speed)
        Motor(2, 1, speed)
        Motor(3, -1, speed)
        Motor(4, -1, speed)
        time.sleep(0.75)
        motorStop()
    else:
        print("Key Enter or No button - Nothing to do")

def recordButtonsUntilEnter():
    recordedMovements = []
    buffer = [1]
    adcValue = 0
    while adcValue < 150 or adcValue > 200: # Button enter pushed
        device.write_then_readinto(bytes([control_byte]), buffer)
        adcValue = buffer[0]
        if adcValue < 150:
            # Wait until button is released
            while buffer[0] <= 200:
                device.write_then_readinto(bytes([control_byte]), buffer)

            recordedMovements.append(adcValue)
            ledsMatrix.show_str("←" if adcValue < 10 else "↑" if adcValue < 50 else "↓" if adcValue < 100 else "→")
        time.sleep(0.1)

    releaseTime = 0
        
    while adcValue > 150 and adcValue < 200 and releaseTime <= 2.0: # Button enter released
        device.write_then_readinto(bytes([control_byte]), buffer)
        adcValue = buffer[0]
        time.sleep(0.1)
        releaseTime += 0.1

    return recordedMovements, releaseTime

def getButton(adcValue):
    if adcValue < 10:
        return 0
    elif adcValue < 50:
        return 25
    elif adcValue < 100:
        return 75
    elif adcValue < 150:
        return 125
    else:
        return 200

if __name__ == "__main__":
    ledsMatrix = CustomLedsMatrix()
    buffer = [1]
    
    while True:
        recordedMovements, releaseTime = recordButtonsUntilEnter()
            
        if releaseTime > 2.0: # If button enter is pushed for more than 2 seconds, switch the game
            print("Switching game")
            ledsMatrix.show_str("GO?")
            randomMovements = random.sample([0, 25, 75, 125], 3) # Randomly generate 3 movements to make the user guess the game mode
            recordButtonsUntilEnter() # Wait for button enter pushed
            print("Starting movements")
            ledsMatrix.show_str("GO!")
            for i in randomMovements:
                moveRobot(i)
            print("Guess movements and press buttons")
            i = 0
            while i < len(randomMovements):
                recordedMovements, releaseTime = recordButtonsUntilEnter()
                if len(recordedMovements) == 0 or getButton(recordedMovements[-1]) != randomMovements[i]:
                    print("Wrong movement, try again")
                    ledsMatrix.show_str("🙁")
                else:
                    print("Correct movement")
                    ledsMatrix.show_str("🙂")
                    i += 1
            print("Congratulations, you won!")
            ledsMatrix.show_str("😀")
        else:
            print("Starting movements")
            ledsMatrix.show_str("😀")
            for i in recordedMovements:
                moveRobot(i)
