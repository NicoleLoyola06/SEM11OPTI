Taller 2: Detección de Manos con OpenCV y MediaPipe
Estudiante: Andrea Nicole Loyola Mendoza

Curso: Optimización y Simulación de Sistemas

Sesión: 11

Docente: Mg. Huerta Rojas, Miguel Angel

Universidad: Universidad Privada San Juan Bautista — Filial Chincha

Descripción
Aplicación de detección y clasificación de manos en tiempo real usando la cámara web. 
El sistema detecta los 21 puntos (landmarks) de la mano y clasifica el gesto mostrado.

Tecnologías usadas
LibreríaVersiónRolPython3.13.3
Lenguaje baseOpenCV (cv2)4.13.0
Captura de video, dibujo en pantalla
MediaPipe0.10.35
Detección de landmarks de la manoNumPy2.2.6
Manejo de arrays de imagen

Gestos que detecta
GestoDescripciónMano CerradaNingún dedo extendidoMano AbiertaLos 5 dedos extendidosPulgar ArribaSolo el pulgar extendidoSeñal VÍndice y medio extendidosSeñalandoSolo el índice extendidoRockÍndice y meñique extendidos

Instalación
bashpip install opencv-python mediapipe==0.10.35 numpy

La primera vez que se ejecuta, el programa descarga automáticamente el modelo hand_landmarker.task (~30 MB). Se requiere conexión a internet.


Cómo ejecutar
bashpython Taller2.py
Presiona Q para cerrar la ventana.

Estructura del código
Taller2.py
├── Descarga del modelo hand_landmarker.task
├── clasificar_gesto()       → clasifica el gesto según landmarks
├── CONNECTIONS              → pares de puntos para dibujar el esqueleto
├── HandLandmarker           → detector de manos (MediaPipe nueva API)
└── Bucle principal
    ├── Captura frame con OpenCV
    ├── Detecta mano con MediaPipe
    ├── Dibuja landmarks y bounding box con OpenCV
    └── Muestra el gesto clasificado en pantalla
