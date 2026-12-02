import network
import time

SSID = "ZLT S50_CC91"
PASSWORD = "4GGz3QU7g32oPLSG"

wlan = network.WLAN(network.STA_IF)
wlan.active(True)
wlan.connect(SSID, PASSWORD)

print("Connecting to Wi-Fi...")
timeout = 15
while not wlan.isconnected() and timeout > 0:
    time.sleep(1)
    timeout -= 1
    print("Waiting...", timeout)

if wlan.isconnected():
    print("Connected!")
    print("Network config:", wlan.ifconfig())
else:
    print("Failed to connect. Status code:", wlan.status())