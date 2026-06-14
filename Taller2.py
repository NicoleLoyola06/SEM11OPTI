import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
import numpy as np
import urllib.request

# -------------------------------------------------------
# Descargar el modelo si no existe
# -------------------------------------------------------
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Descargando modelo de manos...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_PATH)
    print("Modelo descargado.")

# -------------------------------------------------------
# Clasificador de gestos
# -------------------------------------------------------
def clasificar_gesto(hand_landmarks):
    puntos = [(lm.x, lm.y) for lm in hand_landmarks]
    dedos = []
    dedos.append(1 if puntos[4][0] > puntos[3][0] else 0)
    for punta, nudo in [(8,6),(12,10),(16,14),(20,18)]:
        dedos.append(1 if puntos[punta][1] < puntos[nudo][1] else 0)
    total = sum(dedos)
    if total == 0:               return "Mano Cerrada"
    elif total == 5:             return "Mano Abierta"
    elif dedos == [1,0,0,0,0]:  return "Pulgar Arriba"
    elif dedos == [0,1,1,0,0]:  return "Señal V"
    elif dedos == [0,1,0,0,0]:  return "Señalando"
    elif dedos == [0,1,0,0,1]:  return "Rock"
    else:                        return f"Gesto ({total} dedos)"

# -------------------------------------------------------
# Conexiones de la mano para dibujar
# -------------------------------------------------------
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

# -------------------------------------------------------
# Configurar MediaPipe nueva API
# -------------------------------------------------------
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.VIDEO
)
landmarker = HandLandmarker.create_from_options(options)

# -------------------------------------------------------
# Captura de video
# -------------------------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: No se puede abrir la cámara.")
    exit()

print("Cámara iniciada. Presiona Q para salir.")

timestamp_ms = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    timestamp_ms += 33

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            puntos_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            for a, b in CONNECTIONS:
                cv2.line(frame, puntos_px[a], puntos_px[b], (0, 200, 0), 2)
            for px, py in puntos_px:
                cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

            xs = [p[0] for p in puntos_px]
            ys = [p[1] for p in puntos_px]
            x1, y1 = max(min(xs)-20, 0), max(min(ys)-20, 0)
            x2, y2 = min(max(xs)+20, w), min(max(ys)+20, h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            gesto = clasificar_gesto(hand_landmarks)
            cv2.putText(frame, gesto, (x1, y1 - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    cv2.putText(frame, "Presiona Q para salir", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow("Taller 2 - Deteccion de Manos", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

landmarker.close()
cap.release()
cv2.destroyAllWindows()
print("Programa cerrado.")