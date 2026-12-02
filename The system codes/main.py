import network
import socket
import time
from machine import Pin, PWM

SSID = "ZLT S50_CC91"
PASSWORD = "4GGz3QU7g32oPLSG"
SERVER_IP = "192.168.8.183"
PORT = 5001

wlan = network.WLAN(network.STA_IF)
wlan.active(True)
wlan.connect(SSID, PASSWORD)

while not wlan.isconnected():
    time.sleep(0.5)
sock = socket.socket()
sock.connect((SERVER_IP, 5001))
sock.settimeout(0.5)
ir_sensor = Pin(15, Pin.IN)

in1 = Pin(16, Pin.OUT)
in2 = Pin(17, Pin.OUT)
ena = PWM(Pin(18))
ena.freq(1000)

servo1 = PWM(Pin(19))
servo1.freq(50)

servo2 = PWM(Pin(20))
servo2.freq(50)

def set_servo_angle(servo, angle):
    min_duty = 1638
    max_duty = 8192
    duty = int(min_duty + (angle / 180) * (max_duty - min_duty))
    servo.duty_u16(duty)

def belt_forward(speed=45000):
    in1.value(1)
    in2.value(0)
    ena.duty_u16(speed)

def belt_stop():
    in1.value(0)
    in2.value(0)
    ena.duty_u16(0)

set_servo_angle(servo1, 90)
set_servo_angle(servo2, 90)
belt_stop()

state = "IDLE"

while True:
    if state == "IDLE":
        if ir_sensor.value() == 0:
            belt_forward()
            try:
                sock.send (b"OBJECT_DETECTED\n")
                state = "WAITING_COMMAND"
            except:
                pass
            time.sleep(0.2)

    elif state == "WAITING_COMMAND":
        try:
            cmd = sock.recv(1024).decode('utf-8').strip()

            if cmd == "STOP_AND_SCAN":
                belt_stop()
            elif cmd == "HDPE":
                set_servo_angle(servo1, 180)
                belt_forward()
                time.sleep(3)
                set_servo_angle(servo1, 90)
                belt_stop()
                state = "IDLE"
            elif cmd == "PET":
                set_servo_angle(servo1, 0)
                belt_forward()
                time.sleep(3)
                set_servo_angle(servo1, 90)
                belt_stop()
                state = "IDLE"
            elif cmd == "PP":
                set_servo_angle(servo2, 180)
                belt_forward()
                time.sleep(4.5)
                set_servo_angle(servo2, 90)
                belt_stop()
                state = "IDLE"
            elif cmd == "OTHER":
                belt_forward()
                time.sleep(6)
                belt_stop()
                state = "IDLE"
        except:
            pass
        time.sleep(0.1)