from ultralytics import YOLO
import cv2
import serial
import time
import threading # Importamos threading completo para el servidor web
from flask import Flask, Response # Librería para la web

# --- CONFIGURACIÓN FLASK (WEB) ---
app = Flask(__name__)
outputFrame = None # Variable para guardar la imagen que se enviará
lock = threading.Lock() # Candado para que no choquen los procesos

# --- CONFIGURACIÓN ORIGINAL ---
MODEL_PATH = '/home/pi/mi_robot/best.pt' # (Asegúrate que la ruta sea correcta)
CONFIDENCE = 0.35      
PUERTO_SERIAL = '/dev/ttyACM0'

# --- CONFIGURACIÓN DE VELOCIDAD (MODO CARACOL) ---
TIEMPO_IMPULSO = 0.08  
TIEMPO_PAUSA = 2.0      

# --- CLASE CÁMARA RÁPIDA ---
class CameraStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        # Resolución Estándar (640x480)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, args=()).start()
        return self

    def update(self):
        while True:
            if self.stopped:
                return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

# --- CONEXIÓN ARDUINO ---
try:
    arduino = serial.Serial(PUERTO_SERIAL, 9600, timeout=1)
    time.sleep(2)
    print("✅ Arduino Conectado.")
except:
    try:
        # Intento secundario por si cambia de puerto
        arduino = serial.Serial('/dev/ttyUSB0', 9600, timeout=1)
        time.sleep(2)
        print("✅ Arduino Conectado en USB0.")
    except:
        print("⚠️ Arduino no encontrado (Modo Prueba).")
        arduino = None

def enviar(cmd):
    if arduino:
        try:
            arduino.write(cmd.encode())
        except:
            pass

# --- FUNCIONES DEL SERVIDOR WEB ---
def generate():
    global outputFrame, lock
    while True:
        with lock:
            if outputFrame is None:
                continue
            # Comprimimos a JPG para enviar por WiFi
            (flag, encodedImage) = cv2.imencode(".jpg", outputFrame)
            if not flag:
                continue
        # Enviamos la imagen por partes (streaming)
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
              bytearray(encodedImage) + b'\r\n')

@app.route("/")
def index():
    return Response(generate(), mimetype = "multipart/x-mixed-replace; boundary=frame")

# --- HILO PRINCIPAL DEL ROBOT ---
def start_robot_logic():
    global outputFrame, lock
    
    # INICIALIZAR
    print("Cargando cerebro...")
    model = YOLO(MODEL_PATH)
    print("Iniciando cámara HD...")
    cam = CameraStream().start()
    time.sleep(1)

    # Variables de estado
    ultimo_tiempo_movimiento = time.time()
    moviendo = False
    modo_limpieza = False
    inicio_limpieza = 0

    print("🐌 ROBOT MODO CARACOL HD WEB. Listo.")

    try:
        while True:
            # 1. OBTENER FRAME
            frame = cam.read()
            if frame is None: break

            # 2. DETECCIÓN (CONSTANTE)
            suciedad_detectada = False
            
            # imgsz=320 para velocidad de pensamiento
            results = model(frame, imgsz=320, conf=CONFIDENCE, verbose=False)
            
            for r in results:
                if len(r.boxes) > 0:
                    suciedad_detectada = True
                    frame = r.plot() # Dibuja las cajas
                    break

            # 3. CEREBRO DE CONTROL (TU LÓGICA EXACTA)
            tiempo_actual = time.time()

            if modo_limpieza:
                if tiempo_actual - inicio_limpieza > 5:
                    print("✅ Limpieza terminada.")
                    enviar('P')
                    modo_limpieza = False
                    ultimo_tiempo_movimiento = time.time()
                else:
                    pass
                
                # Texto en pantalla
                cv2.putText(frame, "LIMPIANDO...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            elif suciedad_detectada:
                print("🛑 ¡SUCIEDAD! -> LIMPIANDO")
                enviar('S')
                time.sleep(0.1)
                enviar('G')
                modo_limpieza = True
                inicio_limpieza = time.time()
                
                cv2.putText(frame, "DETECTADO!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

            else:
                # --- PATRULLAJE "PASO A PASO" ---
                if moviendo:
                    if tiempo_actual - ultimo_tiempo_movimiento > TIEMPO_IMPULSO:
                        enviar('S')
                        moviendo = False
                        ultimo_tiempo_movimiento = tiempo_actual
                else:
                    if tiempo_actual - ultimo_tiempo_movimiento > TIEMPO_PAUSA:
                        enviar('A')
                        moviendo = True
                        ultimo_tiempo_movimiento = tiempo_actual
                
                cv2.putText(frame, "PATRULLANDO", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 4. ACTUALIZAR IMAGEN PARA LA WEB
            # En lugar de cv2.imshow, guardamos la imagen para el servidor
            with lock:
                outputFrame = frame.copy()
            
            # Pequeña pausa para no saturar el procesador
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("Apagando...")

    finally:
        enviar('S')
        enviar('P')
        cam.stop()
        if arduino: arduino.close()

# --- ARRANQUE FINAL ---
if __name__ == '__main__':
    # 1. Arrancar el cerebro del robot en un hilo secundario
    t = threading.Thread(target=start_robot_logic)
    t.daemon = True
    t.start()

    # 2. Arrancar el servidor web (Esto bloquea el hilo principal, por eso va al final)
    # host='0.0.0.0' permite que entres desde otra computadora
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)