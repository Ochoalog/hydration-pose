"""
💧 Hydration Monitor — Monitora quantas vezes a pessoa bebe água no trabalho
Compatível com MediaPipe 0.10+ (Tasks API) E com a API legada 0.9.x
+ YOLOv8 (detecção de garrafa) + OpenCV

Uso:
    python monitor.py                  # webcam padrão
    python monitor.py --source 1       # webcam secundária
    python monitor.py --source video.mp4
    python monitor.py --no-yolo        # só detecção por cor (mais leve)
    python monitor.py --no-skeleton    # sem esqueleto na tela
"""

import cv2
import time
import json
import math
import datetime
import argparse
from pathlib import Path
import urllib.request

import numpy as np
import mediapipe as mp

# ─────────────────────────────────────────────────────────────────────────────
# Detecta qual API do MediaPipe está disponível
# MediaPipe 0.10+ mudou para "Tasks API" e removeu mp.solutions no Windows
# ─────────────────────────────────────────────────────────────────────────────
NEW_MP_API  = False
LEGACY_MP   = False

try:
    from mediapipe.tasks import python as _mp_tasks
    from mediapipe.tasks.python import vision as _mp_vision
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions
    NEW_MP_API = True
    print("[INFO] MediaPipe Tasks API (0.10+) detectada.")
except Exception as _e1:
    try:
        _mp_pose    = mp.solutions.pose
        _mp_drawing = mp.solutions.drawing_utils
        LEGACY_MP   = True
        print("[INFO] MediaPipe API legada (0.9.x) detectada.")
    except Exception as _e2:
        raise RuntimeError(
            "Nenhuma API do MediaPipe funcionou.\n"
            f"  Tasks API erro: {_e1}\n"
            f"  Legacy  erro:   {_e2}\n"
            "Execute: pip install mediapipe>=0.10"
        )

# ─────────────────────────────────────────────────────────────────────────────
# YOLOv8 (opcional)
# ─────────────────────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[AVISO] ultralytics não instalado — usando detecção por cor.")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAÇÕES
# ─────────────────────────────────────────────────────────────────────────────
COOLDOWN_SECONDS   = 10       # intervalo mínimo entre dois goles registrados
DRINK_HOLD_FRAMES  = 3        # frames seguidos necessários para registrar
WRIST_NOSE_THRESH  = 0.18     # limiar de distância normalizada pulso→nariz
SAVE_LOG           = True
LOG_FILE           = "hydration_log.json"
REMINDER_INTERVAL  = 45 * 60  # lembrete de hidratação a cada 45 min

# índices de landmarks (iguais em ambas as APIs)
IDX_NOSE        = 0
IDX_LEFT_WRIST  = 15
IDX_RIGHT_WRIST = 16
IDX_LEFT_ELBOW  = 13
IDX_RIGHT_ELBOW = 14


# ─────────────────────────────────────────────────────────────────────────────
# ESTADO DA SESSÃO
# ─────────────────────────────────────────────────────────────────────────────
class HydrationTracker:
    def __init__(self):
        self.drink_count     = 0
        self.last_drink_time = 0.0
        self.drink_frames    = 0
        self.events          = []
        self.session_start   = time.time()
        self.last_reminder   = time.time()
        self.show_reminder   = False
        self.reminder_ts     = 0.0

    def register_drink(self):
        now = time.time()
        if now - self.last_drink_time < COOLDOWN_SECONDS:
            return False
        self.drink_count    += 1
        self.last_drink_time = now
        ev = {
            "event":     self.drink_count,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        self.events.append(ev)
        print(f"[💧] Bebeu água! Total: {self.drink_count}  às {ev['timestamp']}")
        if SAVE_LOG:
            self._save_log()
        return True

    def _save_log(self):
        data = {
            "session_start": datetime.datetime.fromtimestamp(
                self.session_start).isoformat(),
            "total_drinks": self.drink_count,
            "events": self.events,
        }
        Path(LOG_FILE).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def maybe_remind(self):
        if time.time() - self.last_reminder > REMINDER_INTERVAL:
            self.last_reminder = time.time()
            self.show_reminder = True
            self.reminder_ts   = time.time()
            print("[🔔] Lembrete: beba água!")

    def check_reminder_expire(self):
        if self.show_reminder and time.time() - self.reminder_ts > 5:
            self.show_reminder = False


# ─────────────────────────────────────────────────────────────────────────────
# HEURÍSTICA DE POSE DE BEBER
# ─────────────────────────────────────────────────────────────────────────────
def check_drinking_pose(lm_list) -> bool:
    """
    Recebe lista de landmarks com atributos .x .y (normalizados).
    Retorna True se algum pulso estiver perto do nariz e o braço levantado.
    """
    if len(lm_list) <= max(IDX_RIGHT_WRIST, IDX_RIGHT_ELBOW):
        return False
    nose = lm_list[IDX_NOSE]
    for wi, ei in [(IDX_LEFT_WRIST, IDX_LEFT_ELBOW),
                   (IDX_RIGHT_WRIST, IDX_RIGHT_ELBOW)]:
        w, e = lm_list[wi], lm_list[ei]
        d = math.hypot(w.x - nose.x, w.y - nose.y)
        if d < WRIST_NOSE_THRESH and w.y < e.y:   # perto E braço levantado
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# WRAPPER POSE — nova Tasks API (MediaPipe 0.10+)
# ─────────────────────────────────────────────────────────────────────────────

_MODEL_PATH = "pose_landmarker_heavy.task"

def _download_model():
    if Path(_MODEL_PATH).exists():
        return
    url = ("https://storage.googleapis.com/mediapipe-models/"
           "pose_landmarker/pose_landmarker_heavy/float16/latest/"
           "pose_landmarker_heavy.task")
    print(f"[INFO] Baixando modelo pose HEAVY (~25 MB): {_MODEL_PATH} ...")
    urllib.request.urlretrieve(url, _MODEL_PATH)
    print("[INFO] Modelo baixado com sucesso.")


class PoseDetectorNew:
    def __init__(self, draw_skeleton=True):
        _download_model()
        self.draw = draw_skeleton
        base  = _mp_tasks.BaseOptions(model_asset_path=_MODEL_PATH)
        opts  = PoseLandmarkerOptions(
            base_options=base,
            running_mode=_mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.1,
            min_pose_presence_confidence=0.1,
            min_tracking_confidence=0.1,
        )
        self.lmk  = PoseLandmarker.create_from_options(opts)
        self._ts  = 0

    def process(self, bgr):
        """Retorna (pose_detected: bool, frame anotado)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._ts += 33
        res = self.lmk.detect_for_video(mp_img, self._ts)

        out = bgr.copy()
        detected = False
        if res.pose_landmarks:
            lms = res.pose_landmarks[0]
            detected = check_drinking_pose(lms)
            if self.draw:
                _draw_skeleton(out, lms)
        return detected, out

    def close(self):
        self.lmk.close()


def _draw_skeleton(frame, lms):
    h, w = frame.shape[:2]
    CONN = [(11,12),(11,13),(13,15),(12,14),(14,16),
            (11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in lms]
    for a, b in CONN:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], (100,160,255), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, (180,220,255), -1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# WRAPPER POSE — API legada (MediaPipe 0.9.x)
# ─────────────────────────────────────────────────────────────────────────────
class PoseDetectorLegacy:
    def __init__(self, draw_skeleton=True):
        self.draw = draw_skeleton
        self.pose = _mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.1,
            min_tracking_confidence=0.1,
        )

    def process(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        out = bgr.copy()
        detected = False
        if res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            detected = check_drinking_pose(lms)
            if self.draw:
                _mp_drawing.draw_landmarks(
                    out, res.pose_landmarks, _mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=_mp_drawing.DrawingSpec(
                        color=(180,220,255), thickness=2, circle_radius=3),
                    connection_drawing_spec=_mp_drawing.DrawingSpec(
                        color=(100,160,255), thickness=2),
                )
        return detected, out

    def close(self):
        self.pose.close()


# ─────────────────────────────────────────────────────────────────────────────
# DETECÇÃO DE GARRAFA / COPO
# ─────────────────────────────────────────────────────────────────────────────
def detect_bottle_yolo(model, frame) -> bool:
    res = model(frame, verbose=False, conf=0.10, iou=0.45)
    for r in res:
        for cls in r.boxes.cls.cpu().numpy().astype(int):
            if cls in (39, 41):   # COCO: bottle=39, cup=41
                return True
    return False


def detect_bottle_color(frame) -> bool:
    """Fallback por cor para garrafas plásticas azuis/transparentes."""
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (90, 40, 150), (130, 255, 255))
    mask2 = cv2.inRange(hsv, (75, 40, 100), (95,  255, 255))
    mask  = cv2.bitwise_or(mask1, mask2)
    ratio = mask.sum() / (frame.shape[0] * frame.shape[1] * 255)
    return ratio > 0.01


# ─────────────────────────────────────────────────────────────────────────────
# HUD
# ─────────────────────────────────────────────────────────────────────────────
_BLUE   = (255, 160,  50)
_GREEN  = ( 80, 220, 100)
_YELLOW = ( 30, 220, 220)
_RED    = ( 60,  60, 230)
_WHITE  = (240, 240, 240)


def draw_hud(frame, tracker, pose_ok, bottle_ok):
    h, w = frame.shape[:2]

    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (268, 172), (10,10,10), -1)
    cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "HYDRATION MONITOR", (18, 32),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, _BLUE, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Goles hoje:  {tracker.drink_count}", (18, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, _WHITE, 1, cv2.LINE_AA)

    el = int(time.time() - tracker.session_start)
    cv2.putText(frame, f"Sessao: {el//3600:02d}:{(el%3600)//60:02d}:{el%60:02d}",
                (18, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.50, _WHITE, 1, cv2.LINE_AA)

    if tracker.last_drink_time:
        s = int(time.time() - tracker.last_drink_time)
        cv2.putText(frame, f"Ultimo: {s//60:02d}:{s%60:02d} atras",
                    (18, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.50, _YELLOW, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Ultimo:  --", (18, 112),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, _YELLOW, 1, cv2.LINE_AA)

    pcol = _GREEN if pose_ok   else _RED
    bcol = _GREEN if bottle_ok else _RED
    cv2.circle(frame, (18, 138), 6, pcol, -1)
    cv2.putText(frame, "Pose beber", (30, 143),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, pcol, 1, cv2.LINE_AA)
    cv2.circle(frame, (148, 138), 6, bcol, -1)
    cv2.putText(frame, "Garrafa", (160, 143),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, bcol, 1, cv2.LINE_AA)

    # barra de progresso
    meta  = 8
    ratio = min(tracker.drink_count / meta, 1.0)
    bx, by, bw, bh = 18, 156, 230, 10
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (50,50,50), -1)
    cv2.rectangle(frame, (bx, by), (bx+int(bw*ratio), by+bh), _BLUE, -1)
    cv2.putText(frame, f"Meta {tracker.drink_count}/{meta}", (bx+bw+5, by+9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, _WHITE, 1, cv2.LINE_AA)

    # lembrete
    if tracker.show_reminder:
        ov2 = frame.copy()
        cv2.rectangle(ov2,(w//2-200,h//2-35),(w//2+200,h//2+35),(0,100,200),-1)
        cv2.addWeighted(ov2, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame, " Hora de beber agua! ", (w//2-175, h//2+8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.80, _WHITE, 2, cv2.LINE_AA)
        tracker.check_reminder_expire()

    # flash verde ao registrar
    cr = max(0, COOLDOWN_SECONDS - (time.time() - tracker.last_drink_time))
    if tracker.last_drink_time and cr > COOLDOWN_SECONDS - 1.5:
        ov3 = frame.copy()
        cv2.rectangle(ov3, (0,0),(w,h),(0,180,60),-1)
        alpha = (cr - (COOLDOWN_SECONDS-1.5)) / 1.5 * 0.35
        cv2.addWeighted(ov3, alpha, frame, 1-alpha, 0, frame)


# ─────────────────────────────────────────────────────────────────────────────
# LOOP PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
def run(source=0, use_yolo=True, show_skeleton=True):
    # YOLO
    model = None
    if use_yolo and YOLO_AVAILABLE:
        print("[INFO] Carregando YOLOv8n... (1ª vez baixa ~6 MB)")
        model = _YOLO("yolov8n.pt")
        print("[INFO] YOLO pronto.")
    else:
        print("[INFO] Deteccao de garrafa por cor ativada.")

    # Detector de pose
    if NEW_MP_API:
        detector = PoseDetectorNew(draw_skeleton=show_skeleton)
    else:
        detector = PoseDetectorLegacy(draw_skeleton=show_skeleton)

    # Câmera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERRO] Nao foi possivel abrir: {source}")
        detector.close()
        return

    tracker   = HydrationTracker()
    frame_idx = 0
    print("\n[💧] Monitoramento iniciado!  Q = sair  |  S = salvar log\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # processa 1 em cada 2 frames para melhor performance
        if frame_idx % 1 != 0:
            cv2.imshow("Hydration Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        pose_ok, frame = detector.process(frame)
        bottle_ok = (detect_bottle_yolo(model, frame)
                     if model else detect_bottle_color(frame))

        # lógica de contagem
        if pose_ok and bottle_ok:
            tracker.drink_frames += 1
            if tracker.drink_frames >= DRINK_HOLD_FRAMES:
                tracker.register_drink()
                tracker.drink_frames = 0
        else:
            tracker.drink_frames = max(0, tracker.drink_frames - 1)

        tracker.maybe_remind()
        draw_hud(frame, tracker, pose_ok, bottle_ok)

        cv2.imshow("Hydration Monitor", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            tracker._save_log()
            print(f"[INFO] Log salvo em {LOG_FILE}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    # resumo
    el = int(time.time() - tracker.session_start)
    print(f"\n{'='*40}")
    print(f"  RESUMO DA SESSAO")
    print(f"  Duracao:  {el//3600}h {(el%3600)//60}min")
    print(f"  Goles:    {tracker.drink_count}")
    if tracker.events:
        print(f"  Primeiro: {tracker.events[0]['timestamp']}")
        print(f"  Ultimo:   {tracker.events[-1]['timestamp']}")
    print(f"{'='*40}\n")
    if SAVE_LOG:
        tracker._save_log()
        print(f"[INFO] Log salvo em '{LOG_FILE}'")

# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Hydration Monitor")
    ap.add_argument("--source",      default="0",
                    help="Camera (0,1,...) ou caminho para video")
    ap.add_argument("--no-yolo",     action="store_true",
                    help="Desativar YOLO (usa deteccao por cor)")
    ap.add_argument("--no-skeleton", action="store_true",
                    help="Nao exibir esqueleto de pose")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    run(source=src, use_yolo=not args.no_yolo, show_skeleton=not args.no_skeleton)