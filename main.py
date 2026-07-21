"""
phone_stairs_alert (v2 — detección híbrida pose + objeto)
-----------------------------------------------------------
Detecta si una persona está sosteniendo/usando el celular mientras sube o
baja escaleras, combinando dos modelos de la Tasks API de MediaPipe:

  1. ObjectDetector (EfficientDet-Lite0, COCO)  -> localiza el celular en el frame
  2. PoseLandmarker                              -> localiza las muñecas de la persona

La señal de alerta es: "hay un celular detectado y su posición está cerca
de una muñeca de la persona" (es decir, lo está sosteniendo), sostenido
durante varios frames consecutivos.

Este enfoque reemplaza la versión anterior basada solo en heurísticas de
postura (cabeza agachada + brazos al pecho), que resultó poco confiable,
especialmente con cámaras en ángulo elevado.

Requiere DOS archivos de modelo en la misma carpeta:

  pose_landmarker_lite.task
    curl -o pose_landmarker_lite.task -L https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task

  efficientdet_lite0.tflite
    curl -o efficientdet_lite0.tflite -L https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite

Uso:
    python main.py
    (presiona 'q' para salir)
"""

import os
import time
import math
import csv
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks_python
from mediapipe.tasks.python import vision as mp_vision
import subprocess

# --------------------------------------------------------------------------
# Configuración
# --------------------------------------------------------------------------

CAM_INDEX = 0
POSE_MODEL_PATH = "pose_landmarker_lite.task"
OBJ_MODEL_PATH = "efficientdet_lite2.tflite"   # más preciso que lite0, ver README para lite0 vs lite2

ALERT_COOLDOWN_SEC = 4.0

PHONE_SCORE_MIN = 0.30         # confianza mínima del detector de objetos para aceptar "cell phone"
                                # (bajado de 0.35: con la ventana temporal tolerante, un umbral algo
                                # más laxo captura más detecciones débiles sin disparar solo)
PHONE_WRIST_DIST_FACTOR = 1.3  # qué tan cerca debe estar el centro del celular de una muñeca,
                                # como múltiplo del tamaño (ancho/alto) de la caja del celular
PHONE_MIN_AREA_RATIO = 0.004   # Tier B (sin muñeca visible): área mínima del celular relativa
                                # al frame para considerarlo "en primer plano" (no en el fondo)

# Ventana de tiempo real (no de conteo de frames) tolerante a detecciones perdidas.
# Usar segundos en vez de frames evita que el comportamiento cambie si el FPS baja
# (por ejemplo al usar un modelo más pesado como efficientdet_lite2).
VENTANA_SEGUNDOS = 1.0      # cuánto tiempo hacia atrás se evalúa
MIN_RATIO_VENTANA = 0.40   # fracción de muestras en la ventana que deben ser True

VISIBILITY_MIN = 0.4

LEFT_WRIST, RIGHT_WRIST = 15, 16

ALERT_SOUND_PATH = "/System/Library/Sounds/Glass.aiff"


# --------------------------------------------------------------------------
# Sonido de alerta
# --------------------------------------------------------------------------

def reproducir_alerta():
    try:
        subprocess.Popen(["afplay", ALERT_SOUND_PATH])
    except Exception as e:
        print(f"[WARN] No se pudo reproducir el sonido: {e}")


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

def distancia(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def landmark_visible(lm):
    v = getattr(lm, "visibility", 1.0)
    return v is None or v >= VISIBILITY_MIN


def extraer_munecas(pose_landmarks, w, h):
    """Devuelve dict con las muñecas visibles en píxeles, ej: {'izq': (x,y), 'der': (x,y)}"""
    munecas = {}
    if not pose_landmarks:
        return munecas
    landmarks = pose_landmarks[0]
    if landmark_visible(landmarks[LEFT_WRIST]):
        lm = landmarks[LEFT_WRIST]
        munecas["izq"] = (lm.x * w, lm.y * h)
    if landmark_visible(landmarks[RIGHT_WRIST]):
        lm = landmarks[RIGHT_WRIST]
        munecas["der"] = (lm.x * w, lm.y * h)
    return munecas


def detectar_celular_en_mano(detecciones_obj, munecas, w, h):
    """
    Revisa las detecciones de 'cell phone' con score suficiente.

    Tier A (fuerte): el celular está cerca de una muñeca visible -> en_mano=True
    Tier B (respaldo): no hay muñeca visible en este frame, pero el celular
        detectado tiene buen tamaño relativo al frame (no es un objeto lejano
        en el fondo) -> se cuenta también como en_mano=True, con menor certeza.
        Esto cubre el caso común de que la propia mano/celular tape la muñeca
        justo cuando la persona está mirando la pantalla.

    Devuelve (celular_en_mano: bool, debug_info: dict | None).
    debug_info se llena si se detectó CUALQUIER celular válido, exista o no
    una muñeca cerca -- así el CSV permite diagnosticar cada caso por separado.
    """
    mejor = None  # (criterio_ordenamiento, bbox, score, lado, tier)
    frame_area = w * h

    for det in detecciones_obj:
        if not det.categories:
            continue
        cat = det.categories[0]
        if cat.category_name != "cell phone" or cat.score < PHONE_SCORE_MIN:
            continue

        bbox = det.bounding_box
        centro = (bbox.origin_x + bbox.width / 2, bbox.origin_y + bbox.height / 2)
        tam_ref = max(bbox.width, bbox.height)
        if tam_ref < 1e-3:
            continue

        if munecas:
            for lado, p_muneca in munecas.items():
                d = distancia(centro, p_muneca)
                d_norm = d / tam_ref
                candidato = (d_norm, bbox, cat.score, lado, "A")
                if mejor is None or (mejor[4] == "A" and d_norm < mejor[0]) or mejor[4] == "B":
                    mejor = candidato
        else:
            # Tier B: sin muñeca visible. Usamos el tamaño relativo del celular
            # en el frame como proxy de "está en primer plano / en la mano",
            # en vez de un objeto pequeño y lejano en el fondo.
            area_rel = (bbox.width * bbox.height) / frame_area
            if mejor is None:
                mejor = (area_rel, bbox, cat.score, "?", "B")

    if mejor is None:
        return False, None

    criterio, bbox, score, lado, tier = mejor

    if tier == "A":
        celular_en_mano = criterio <= PHONE_WRIST_DIST_FACTOR
        debug_info = {"dist_norm": criterio, "score": score, "lado": lado, "bbox": bbox, "tier": "A"}
    else:
        celular_en_mano = criterio >= PHONE_MIN_AREA_RATIO
        debug_info = {"dist_norm": criterio, "score": score, "lado": lado, "bbox": bbox, "tier": "B"}

    return celular_en_mano, debug_info


def dibujar_esqueleto_manos(frame, pose_landmarks, w, h):
    if not pose_landmarks:
        return
    landmarks = pose_landmarks[0]
    for idx, color in [(LEFT_WRIST, (0, 200, 255)), (RIGHT_WRIST, (0, 200, 255))]:
        if landmark_visible(landmarks[idx]):
            lm = landmarks[idx]
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 8, color, -1)


def dibujar_detecciones(frame, detecciones_obj):
    for det in detecciones_obj:
        if not det.categories:
            continue
        cat = det.categories[0]
        if cat.category_name != "cell phone" or cat.score < PHONE_SCORE_MIN:
            continue
        bbox = det.bounding_box
        x0, y0 = int(bbox.origin_x), int(bbox.origin_y)
        x1, y1 = int(bbox.origin_x + bbox.width), int(bbox.origin_y + bbox.height)
        cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(
            frame, f"cell phone {cat.score:.2f}", (x0, max(0, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA
        )


# --------------------------------------------------------------------------
# Loop principal
# --------------------------------------------------------------------------

def main():
    for path in (POSE_MODEL_PATH, OBJ_MODEL_PATH):
        if not os.path.exists(path):
            print(f"[ERROR] No se encontró el modelo '{path}'. Revisa las instrucciones de descarga en el encabezado de este archivo.")
            return

    BaseOptions = mp_tasks_python.BaseOptions
    VisionRunningMode = mp_vision.RunningMode

    pose_options = mp_vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    obj_options = mp_vision.ObjectDetectorOptions(
        base_options=BaseOptions(model_asset_path=OBJ_MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        max_results=5,
        score_threshold=PHONE_SCORE_MIN,
        category_allowlist=["cell phone"],
    )

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la cámara.")
        return

    log_file_path = "registro_celular.csv"
    file_exists = os.path.exists(log_file_path)
    log_file = open(log_file_path, mode="a", newline="", encoding="utf-8")
    log_writer = csv.writer(log_file)
    if not file_exists:
        log_writer.writerow([
            "timestamp", "celular_detectado", "score", "lado",
            "dist_o_area", "tier", "alerta_activa"
        ])

    historial_deteccion = []  # lista de (timestamp, celular_en_mano: bool)
    ultima_alerta_ts = 0.0
    inicio = time.time()

    with mp_vision.PoseLandmarker.create_from_options(pose_options) as pose_landmarker, \
         mp_vision.ObjectDetector.create_from_options(obj_options) as object_detector:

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

            resultado_pose = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            resultado_obj = object_detector.detect_for_video(mp_image, timestamp_ms)

            munecas = extraer_munecas(resultado_pose.pose_landmarks, w, h)
            celular_en_mano, debug_info = detectar_celular_en_mano(resultado_obj.detections, munecas, w, h)

            dibujar_esqueleto_manos(frame, resultado_pose.pose_landmarks, w, h)
            dibujar_detecciones(frame, resultado_obj.detections)

            ahora_ts = time.time()
            historial_deteccion.append((ahora_ts, celular_en_mano))
            # Descartar muestras fuera de la ventana temporal
            corte = ahora_ts - VENTANA_SEGUNDOS
            while historial_deteccion and historial_deteccion[0][0] < corte:
                historial_deteccion.pop(0)

            n_muestras = len(historial_deteccion)
            n_true = sum(1 for _, v in historial_deteccion if v)
            ratio_ventana = (n_true / n_muestras) if n_muestras > 0 else 0.0
            # Exigir un mínimo de muestras para no disparar con 1-2 detecciones sueltas
            # justo al iniciar la ventana
            alerta_activa = n_muestras >= 3 and ratio_ventana >= MIN_RATIO_VENTANA

            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            if debug_info is not None:
                log_writer.writerow([
                    timestamp_str, celular_en_mano, round(debug_info["score"], 3),
                    debug_info["lado"], round(debug_info["dist_norm"], 4),
                    debug_info["tier"], alerta_activa
                ])
            else:
                log_writer.writerow([timestamp_str, False, "", "", "", "", alerta_activa])
            log_file.flush()

            if alerta_activa:
                ahora = time.time()
                if ahora - ultima_alerta_ts > ALERT_COOLDOWN_SEC:
                    reproducir_alerta()
                    ultima_alerta_ts = ahora
                cv2.rectangle(frame, (0, 0), (w, 60), (0, 0, 255), -1)
                cv2.putText(
                    frame, "ALERTA: celular en uso", (10, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
                )

            if debug_info is not None:
                criterio_txt = (
                    f"dist_norm={debug_info['dist_norm']:.2f} (umbral {PHONE_WRIST_DIST_FACTOR})"
                    if debug_info["tier"] == "A" else
                    f"area_rel={debug_info['dist_norm']:.4f} (umbral {PHONE_MIN_AREA_RATIO})"
                )
                estado_txt = (
                    f"celular_en_mano={celular_en_mano} [tier {debug_info['tier']}]  "
                    f"score={debug_info['score']:.2f}  lado={debug_info['lado']}  {criterio_txt}  "
                    f"ventana={n_true}/{n_muestras} ({ratio_ventana:.0%}, umbral {MIN_RATIO_VENTANA:.0%})"
                )
            else:
                estado_txt = f"Sin celular detectado  ventana={n_true}/{n_muestras} ({ratio_ventana:.0%})"
            cv2.putText(
                frame, estado_txt, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
            )

            cv2.imshow("Phone Stairs Alert v2", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    log_file.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()