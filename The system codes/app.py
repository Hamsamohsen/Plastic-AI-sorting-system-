from flask import Flask, render_template, jsonify
import cv2
from numpy import info
import socket
import time
import threading

app = Flask(__name__)

pico = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", 5001))
server.listen(1)
print("Waiting for Pico...")
pico, addr = server.accept()
pico.settimeout(0.01)
print("Pico connected:", addr)
time.sleep(2)

INFO_PP = {
    "code": "#5", "full": "Polypropylene",
    "benefits": {
        "en": ["Heat resistant - safe for food containers",
               "Light, tough, chemical resistant",
               "Recyclable and reusable many times"]},
    "uses": {"en": "Food containers, caps, car parts, ropes and fibers"},
    "decision": {"en": "Safe for repeated reuse "},
            
}
INFO_HDPE = {
    "code": "#2", "full": "High-Density Polyethylene",
    "benefits": {
        "en": ["Strong, rigid, impact resistant",
               "Resists chemicals and moisture",
               "Long lifetime, easy to recycle"]},
    "uses": {"en": "Pipes, detergent jugs, plastic lumber, crates and bins"},
    "decision": {"en": "Send to industrial manufacturing lines + can be reused for 2 times"},
}
    
INFO_PET = {
    "code": "#1", "full": "Polyethylene Terephthalate",
    "benefits": {
        "en": ["Clear, light and strong",
               "One of the most widely recycled plastics",
               "rPET saves energy vs. virgin plastic"]},
    "uses": {"en": "Polyester fiber (clothes, carpets), new bottles, strapping"},
    "decision": {"en": "Send to industrial manufacturing lines(rPET) + can be reused for 1 time"},
}            

INFO_OTHERS = {
    "code": "#7", "full": "Other / mixed plastics",
    "benefits": {
        "en": ["Mixed or unidentified plastic type",
               "Dangerous to recycle industrially",
               "Great for manual reuse projects"],
        },
    "uses": {"en": "Planters, desk organizers, handmade decor"},
    "decision": {"en": "Manual recycling (DIY)"},
}
INFO_UNCLEAR = {
    "code": "?", "full": "HDPE or PP - not sure",
    "benefits": {
        "en": ["HDPE and PP look very similar",
               "Move the item closer, improve lighting",
               "Hold it steady and scan again"]},
    "uses": {"en": "-"},
    "decision": {"en": "Unclear - re-scan"},
   }
INFO = {
    "PP": INFO_PP,
    "HDPE": INFO_HDPE,
    "PET": INFO_PET,
    "OTHER": INFO_OTHERS,
    "UNCLEAR": INFO_UNCLEAR,
}

current_status = {
    "type": "في انتظار الجسم...",
    "recommendation": "ضع قطعة البلاستيك على السير لبدء الفرز.",
    "state": "IDLE"
}

def predict_plastic(frame):
    return "HDPE"

def hardware_loop():
    global current_status
    cap = cv2.VideoCapture(0)
    scanning_active = False

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        if pico.recv(1024):
            msg = pico.recv(1024).decode('utf-8').strip()
            if msg == "OBJECT_DETECTED":
                scanning_active = True
                current_status["state"] = "SCANNING"
                current_status["type"] = "scanning, please wait.."
                current_status["recommendation"] = "The system is analyzing the object"

        if scanning_active:
            pico.sendall(b"STOP_AND_SCAN\n")
            time.sleep(0.5)
            
            detected_class = predict_plastic(frame)
            
            pico.sendall(f"{detected_class}\n".encode('utf-8'))
            
            info = INFO.get(detected_class, INFO_UNCLEAR)
            current_status["type"] = detected_class
            current_status["code"] = info["code"]
            current_status["full"] = info["full"]
            current_status["benefits"] = info["benefits"]["en"]
            current_status["uses"] = info["uses"]["en"]
            current_status["decision"] = info["decision"]["en"]
            current_status["recommendation"] = info["uses"]["en"]
         
            
            current_status["state"] = "SORTED"
            
            scanning_active = False

        cv2.imshow("Sorting System Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/data')
def get_data():
    return jsonify(current_status)

if __name__ == '__main__':
    t = threading.Thread(target=hardware_loop, daemon=True)
    t.start()
    app.run(host='0.0.0.0', port=5000, debug=False)