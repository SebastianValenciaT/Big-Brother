"""
phone_stairs_alert
-------------------
Detecta si una persona podría estar usando el celular mientras sube o baja
escaleras, a partir de dos señales de postura obtenidas con la Tasks API de
MediaPipe (mp.tasks.vision.PoseLandmarker):

  1. Cabeza agachada (nariz por debajo de la línea de hombros)
  2. Brazos llevados hacia el pecho (muñecas cerca del torso, entre hombros y caderas)

Cuando ambas condiciones se sostienen por varios frames consecutivos,
se dispara una alerta sonora + un aviso visual en pantalla.

Requiere el archivo de modelo 'pose_landmarker_lite.task' en la misma carpeta.
Descárgalo con:
    curl -o pose_landmarker_lite.task -L https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task

Uso:
    python main.py
    (presiona 'q' para salir)
"""

import os
import time
import math
import csv
from datetime import datetime
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_vision
import subprocess

# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------

CAM_INDEX = 0
MODEL_PATH = "pose_landmarker_lite.task"

FRAMES_TO_CONFIRM = 12
ALERT_COOLDOWN_SEC = 4.0

MIRADA_ABAJO_OFFSET = 0.045  # Desviación respecto a la postura normal para activar alerta (antes 0.07: bajarlo exige menos inclinación de cabeza)
WRIST_TO_CHEST_RATIO_THRESHOLD = 0.85  # Distancia máxima muñeca-torso permitida (antes 0.55: ahora exige menos "pegar" el brazo al cuerpo)

# Ángulo máximo del codo (en grados) para considerar el brazo "flexionado hacia el cuerpo/cara",
# como al sostener el celular. 180° = brazo completamente extendido, 0° = totalmente doblado.
# Es una señal independiente de la distancia al torso: detecta el brazo levantado/doblado
# aunque la muñeca no esté pegada al centro del pecho (ej. celular sostenido a un lado).
ELBOW_ANGLE_MAX = 130

# Configuración de sonido
# Puedes usar cualquier sonido de macOS (ej: "/System/Library/Sounds/Glass.aiff", "Sosumi.aiff", etc.)
# o escribir "say" para activar la síntesis de voz ("Big Brother is watching you")
ALERT_SOUND_PATH = "/System/Library/Sounds/Glass.aiff"

# Usar SOLO la métrica nariz-hombros (estable, ya calibrada). La métrica ojos-orejas
# se desactiva porque tiene una escala mucho más ruidosa e inconsistente cuando el
# brazo/celular tapa parcialmente la cara, lo que invalidaba la calibración dinámica.
USE_EYES_EARS_METRIC = False

VISIBILITY_MIN = 0.4

# Índices de landmarks (33 puntos, mismo esquema que la API vieja)
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24

# Conexiones mínimas para dibujar un esqueleto simple (ya no viene mp.solutions.drawing_utils)
CONNECTIONS = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW), (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW), (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP), (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (NOSE, LEFT_SHOULDER), (NOSE, RIGHT_SHOULDER),
]


# --------------------------------------------------------------------------
# Sonido de alerta (usando afplay o síntesis de voz en macOS)
# --------------------------------------------------------------------------

def reproducir_alerta():
    try:
        if ALERT_SOUND_PATH.lower() == "say":
            # Monica (voz femenina en español) o cualquier voz del sistema
            subprocess.Popen(["say", "-v", "Monica", "Big Brother is watching you"])
        else:
            subprocess.Popen(["afplay", ALERT_SOUND_PATH])
    except Exception as e:
        print(f"[WARN] No se pudo reproducir el sonido: {e}")


# --------------------------------------------------------------------------
# Utilidades geométricas
# --------------------------------------------------------------------------

def distancia(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist_punto_segmento(p, a, b):
    # Vector del segmento AB
    ab = (b[0] - a[0], b[1] - a[1])
    # Vector AP
    ap = (p[0] - a[0], p[1] - a[1])
    # Longitud al cuadrado de AB
    ab_len2 = ab[0]**2 + ab[1]**2
    if ab_len2 < 1e-6:
        return distancia(p, a)
    # Proyección t sobre la recta infinita (limitada al segmento [0, 1])
    t = (ap[0] * ab[0] + ap[1] * ab[1]) / ab_len2
    t = max(0.0, min(1.0, t))
    # Punto proyectado más cercano
    mas_cercano = (a[0] + t * ab[0], a[1] + t * ab[1])
    return distancia(p, mas_cercano)


def angulo_codo(hombro, codo, muneca):
    """
    Ángulo interior del codo (en grados) formado por hombro-codo-muñeca.
    180° = brazo extendido, valores bajos = brazo muy flexionado (típico al
    sostener el celular cerca del cuerpo o la cara).
    """
    v1 = (hombro[0] - codo[0], hombro[1] - codo[1])
    v2 = (muneca[0] - codo[0], muneca[1] - codo[1])
    mag1 = math.hypot(*v1)
    mag2 = math.hypot(*v2)
    if mag1 < 1e-6 or mag2 < 1e-6:
        return 180.0
    cos_ang = (v1[0]*v2[0] + v1[1]*v2[1]) / (mag1 * mag2)
    cos_ang = max(-1.0, min(1.0, cos_ang))
    return math.degrees(math.acos(cos_ang))


def dibujar_ojo(frame, x, y, size=15):
    # Dibuja la esclerótica (blanco del ojo) con contorno suave
    pts = np.array([
        [x - size, y], 
        [x - size//2, y - size//3], 
        [x + size//2, y - size//3], 
        [x + size, y],
        [x + size//2, y + size//3], 
        [x - size//2, y + size//3]
    ], np.int32)
    cv2.fillPoly(frame, [pts], (255, 255, 255))
    # Contorno negro del ojo
    cv2.polylines(frame, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)
    # Dibuja el iris (azul de seguridad de Big Brother)
    cv2.circle(frame, (x, y), size//2, (180, 80, 0), -1, cv2.LINE_AA)
    # Dibuja la pupila (negro)
    cv2.circle(frame, (x, y), size//4, (0, 0, 0), -1, cv2.LINE_AA)
    # Reflejo de luz (blanco)
    cv2.circle(frame, (x - size//6, y - size//6), size//10 + 1, (255, 255, 255), -1, cv2.LINE_AA)


def landmark_visible(lm):
    # visibility puede no venir presente según el modelo; si no está, se asume visible
    v = getattr(lm, "visibility", 1.0)
    return v is None or v >= VISIBILITY_MIN


def evaluar_postura(landmarks, w, h, head_threshold=0.10, wrist_threshold=WRIST_TO_CHEST_RATIO_THRESHOLD):
    """
    Devuelve (cabeza_agachada, brazos_al_pecho, debug_info) donde debug_info
    trae los valores numéricos crudos, útiles para calibrar los umbrales.
    Solo requiere nariz, hombros y muñecas visibles: si las caderas no están
    en cuadro (webcam encuadrando solo torso/cara), se ESTIMA la posición
    de las caderas a partir del ancho de hombros, en vez de descartar el frame.
    """
    requeridos_idx = [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST]
    if not all(landmark_visible(landmarks[i]) for i in requeridos_idx):
        return False, False, None

    def punto_px(idx):
        lm = landmarks[idx]
        return (lm.x * w, lm.y * h)

    p_nariz = punto_px(NOSE)
    p_hombro_izq = punto_px(LEFT_SHOULDER)
    p_hombro_der = punto_px(RIGHT_SHOULDER)
    p_codo_izq = punto_px(LEFT_ELBOW)
    p_codo_der = punto_px(RIGHT_ELBOW)
    p_muneca_izq = punto_px(LEFT_WRIST)
    p_muneca_der = punto_px(RIGHT_WRIST)

    centro_hombros = ((p_hombro_izq[0] + p_hombro_der[0]) / 2,
                       (p_hombro_izq[1] + p_hombro_der[1]) / 2)
    ancho_hombros = distancia(p_hombro_izq, p_hombro_der)
    if ancho_hombros < 1e-3:
        return False, False, None

    # Caderas: usar las reales si son visibles, si no, estimarlas
    # (torso ~1.5x el ancho de hombros, hacia abajo desde la línea de hombros)
    hip_izq_visible = landmark_visible(landmarks[LEFT_HIP])
    hip_der_visible = landmark_visible(landmarks[RIGHT_HIP])
    if hip_izq_visible and hip_der_visible:
        p_cadera_izq = punto_px(LEFT_HIP)
        p_cadera_der = punto_px(RIGHT_HIP)
        centro_caderas = ((p_cadera_izq[0] + p_cadera_der[0]) / 2,
                           (p_cadera_izq[1] + p_cadera_der[1]) / 2)
    else:
        centro_caderas = (centro_hombros[0], centro_hombros[1] + ancho_hombros * 1.5)

    # 1. Medir inclinación de la mirada/cabeza (pitch).
    # Por defecto se usa SIEMPRE nariz-hombros: es la métrica estable y ya calibrada.
    # La de ojos/orejas queda disponible detrás de USE_EYES_EARS_METRIC, pero se
    # desactivó porque su escala es mucho más ruidosa y rompía la calibración dinámica
    # cuando el brazo tapaba parcialmente la cara.
    LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 2, 5, 7, 8
    ojos_orejas_visibles = USE_EYES_EARS_METRIC and all(
        landmark_visible(landmarks[i]) for i in [LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR]
    )

    if ojos_orejas_visibles:
        p_ojo_izq = punto_px(LEFT_EYE)
        p_ojo_der = punto_px(RIGHT_EYE)
        p_oreja_izq = punto_px(LEFT_EAR)
        p_oreja_der = punto_px(RIGHT_EAR)
        
        y_ojos = (p_ojo_izq[1] + p_ojo_der[1]) / 2
        y_orejas = (p_oreja_izq[1] + p_oreja_der[1]) / 2
        dist_orejas = distancia(p_oreja_izq, p_oreja_der)
        
        if dist_orejas > 1e-3:
            # A mayor valor, la mirada está más inclinada hacia abajo (ojos más bajos que orejas)
            mirada_abajo_val = (y_ojos - y_orejas) / dist_orejas
        else:
            mirada_abajo_val = (p_nariz[1] - centro_hombros[1]) / ancho_hombros
    else:
        # Fallback a la caída de nariz respecto a hombros
        mirada_abajo_val = (p_nariz[1] - centro_hombros[1]) / ancho_hombros

    cabeza_agachada = mirada_abajo_val > head_threshold

    # Medir la distancia de la muñeca a la línea central del torso (de hombros a caderas)
    dist_izq = dist_punto_segmento(p_muneca_izq, centro_hombros, centro_caderas) / ancho_hombros
    dist_der = dist_punto_segmento(p_muneca_der, centro_hombros, centro_caderas) / ancho_hombros

    # Bounding box vertical del torso con tolerancia extra hacia abajo (+0.5 * ancho_hombros)
    # Esto permite detectar si sostiene el teléfono a la altura del pecho, estómago o cintura
    y_min = centro_hombros[1] - 0.3 * ancho_hombros
    y_max = centro_caderas[1] + 0.5 * ancho_hombros
    
    muneca_izq_en_torso = y_min <= p_muneca_izq[1] <= y_max
    muneca_der_en_torso = y_min <= p_muneca_der[1] <= y_max

    # Señal adicional: ángulo del codo. Un brazo muy flexionado (ángulo bajo) indica
    # que la mano está cerca del cuerpo/cara aunque no esté alineada con el centro del
    # torso (ej. celular sostenido ligeramente a un lado con un solo brazo).
    angulo_izq = angulo_codo(p_hombro_izq, p_codo_izq, p_muneca_izq)
    angulo_der = angulo_codo(p_hombro_der, p_codo_der, p_muneca_der)
    codo_izq_flexionado = angulo_izq < ELBOW_ANGLE_MAX
    codo_der_flexionado = angulo_der < ELBOW_ANGLE_MAX

    brazo_izq_activo = (dist_izq < wrist_threshold and muneca_izq_en_torso) or codo_izq_flexionado
    brazo_der_activo = (dist_der < wrist_threshold and muneca_der_en_torso) or codo_der_flexionado

    # Basta con que UN solo brazo esté activo (uso con una sola mano)
    brazos_al_pecho = brazo_izq_activo or brazo_der_activo

    debug_info = {
        "caida_cabeza": mirada_abajo_val,
        "dist_izq": dist_izq,
        "dist_der": dist_der,
        "angulo_izq": angulo_izq,
        "angulo_der": angulo_der,
        "caderas_estimadas": not (hip_izq_visible and hip_der_visible),
        "usando_ojos_orejas": ojos_orejas_visibles,
    }

    return cabeza_agachada, brazos_al_pecho, debug_info


def dibujar_esqueleto(frame, landmarks, w, h):
    puntos_px = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, puntos_px[a], puntos_px[b], (0, 255, 0), 2)
    for idx in [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
                LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP]:
        cv2.circle(frame, puntos_px[idx], 4, (0, 200, 255), -1)


# --------------------------------------------------------------------------
# Loop principal
# --------------------------------------------------------------------------

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] No se encontró el modelo '{MODEL_PATH}'.")
        print("Descárgalo con:")
        print("  curl -o pose_landmarker_lite.task -L "
              "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
              "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
        return

    BaseOptions = mp_tasks_python.BaseOptions
    PoseLandmarker = mp_vision.PoseLandmarker
    PoseLandmarkerOptions = mp_vision.PoseLandmarkerOptions
    VisionRunningMode = mp_vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la cámara.")
        return

    # Inicializar registro de posturas en CSV
    log_file_path = "registro_posturas.csv"
    file_exists = os.path.exists(log_file_path)
    log_file = open(log_file_path, mode="a", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    if not file_exists:
        log_writer.writerow([
            "timestamp", 
            "mirada_abajo", 
            "valor_mirada", 
            "brazos_al_pecho", 
            "dist_izq", 
            "dist_der", 
            "angulo_izq",
            "angulo_der",
            "alerta_activa",
            "umbral_mirada"
        ])
    print(f"[INFO] Registrando valores de postura en '{log_file_path}'...")

    # Variables de calibración dinámica de mirada/cabeza
    calibrando = True
    frames_calibracion = []
    baseline_mirada = 0.0
    head_threshold = 0.15  # Umbral temporal inicial antes de calibrar

    contador_postura_sostenida = 0
    ultima_alerta_ts = 0.0
    inicio = time.time()

    with PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Frame no leído, terminando.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - inicio) * 1000)
            resultado = landmarker.detect_for_video(mp_image, timestamp_ms)

            cabeza_agachada = False
            brazos_al_pecho = False
            debug_info = None

            if resultado.pose_landmarks:
                landmarks = resultado.pose_landmarks[0]
                dibujar_esqueleto(frame, landmarks, w, h)
                
                # Obtener valores usando el umbral dinámico de cabeza
                cabeza_agachada, brazos_al_pecho, debug_info = evaluar_postura(
                    landmarks, w, h, head_threshold, WRIST_TO_CHEST_RATIO_THRESHOLD
                )

                if debug_info is not None:
                    # Calibración dinámica automática/manual
                    if calibrando:
                        frames_calibracion.append(debug_info["caida_cabeza"])
                        if len(frames_calibracion) >= 30:
                            baseline_mirada = sum(frames_calibracion) / len(frames_calibracion)
                            # El umbral dinámico es la línea base más un offset (ej: 0.12)
                            head_threshold = baseline_mirada + MIRADA_ABAJO_OFFSET
                            calibrando = False
                            print(f"[INFO] Calibración automática terminada.")
                            print(f"       Línea base (mirada recta): {baseline_mirada:.4f}")
                            print(f"       Nuevo umbral (mirada abajo): {head_threshold:.4f}")

            # Solo evaluar sospecha si ya terminó la calibración
            postura_sospechosa = cabeza_agachada and brazos_al_pecho if not calibrando else False

            if postura_sospechosa:
                contador_postura_sostenida += 1
            else:
                contador_postura_sostenida = 0

            alerta_activa = contador_postura_sostenida >= FRAMES_TO_CONFIRM

            # Registrar los valores en el CSV (en cada frame para garantizar actualización)
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            if debug_info is not None:
                log_writer.writerow([
                    timestamp_str,
                    cabeza_agachada,
                    round(debug_info['caida_cabeza'], 4),
                    brazos_al_pecho,
                    round(debug_info['dist_izq'], 4),
                    round(debug_info['dist_der'], 4),
                    round(debug_info['angulo_izq'], 1),
                    round(debug_info['angulo_der'], 1),
                    alerta_activa,
                    round(head_threshold, 4)
                ])
            else:
                log_writer.writerow([
                    timestamp_str,
                    False,
                    "",
                    False,
                    "",
                    "",
                    "",
                    "",
                    alerta_activa,
                    round(head_threshold, 4)
                ])
            log_file.flush()

            if alerta_activa:
                ahora = time.time()
                if ahora - ultima_alerta_ts > ALERT_COOLDOWN_SEC:
                    reproducir_alerta()
                    ultima_alerta_ts = ahora

                # Rectángulo rojo llamativo más grande (altura de 80px)
                cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 255), -1)
                
                # Dibujar el ojo dibujado vectorialmente
                dibujar_ojo(frame, 45, 40, size=22)
                
                # Dibujar el texto agrandado y en negrita (escala=0.9, grosor=2)
                cv2.putText(
                    frame, "POSIBLE USO DE CELULAR",
                    (90, 52), cv2.FONT_HERSHEY_DUPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA
                )

            # Mostrar estado de calibración en la parte superior si está activo
            if calibrando:
                cv2.rectangle(frame, (0, 0), (w, 40), (0, 165, 255), -1)
                txt_calib = f"CALIBRANDO POSTURA: Mira al frente ({len(frames_calibracion)}/30)"
                cv2.putText(
                    frame, txt_calib, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA
                )

            estado_txt = f"Mirada abajo: {cabeza_agachada}  |  Brazos al pecho: {brazos_al_pecho}"
            cv2.putText(
                frame, estado_txt, (10, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
            )

            # Panel de calibración: valores numéricos crudos vs. sus umbrales
            if debug_info is not None:
                cad_txt = "(estimadas)" if debug_info["caderas_estimadas"] else "(reales)"
                metric_name = "ojos-orejas" if debug_info["usando_ojos_orejas"] else "nariz-hombros"
                calib_status = f"Umbral={head_threshold:.2f} ('c' para recalibrar)"
                debug_txt = (
                    f"mirada_abajo={debug_info['caida_cabeza']:.2f} [{metric_name}] ({calib_status}) | "
                    f"dist_muneca=min({debug_info['dist_izq']:.2f},{debug_info['dist_der']:.2f}) "
                    f"(umbral {WRIST_TO_CHEST_RATIO_THRESHOLD}) {cad_txt}"
                )
                debug_txt2 = (
                    f"angulo_codo: izq={debug_info['angulo_izq']:.0f} der={debug_info['angulo_der']:.0f} "
                    f"(umbral < {ELBOW_ANGLE_MAX})"
                )
                cv2.putText(
                    frame, debug_txt, (10, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
                )
                cv2.putText(
                    frame, debug_txt2, (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
                )

            cv2.imshow("Phone Stairs Alert", frame)
            
            # Capturar teclado para salir ('q') o recalibrar ('c')
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                calibrando = True
                frames_calibracion = []
                print("[INFO] Iniciando calibración manual de postura recta...")

    log_file.close()
    print(f"[INFO] Registro finalizado. Datos guardados en '{log_file_path}'.")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()