from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import cv2

from config import Config, EXERCISE_CONFIG
from pose_detector import PoseDetector
from exercise_analyzer import ExerciseAnalyzer
from ui_overlay import UIOverlay


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Fitness Trainer & Rep Counter",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Path to a video file to analyse instead of a live camera.",
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Capture width (default: 1280).",
    )
    parser.add_argument(
        "--height", type=int, default=720,
        help="Capture height (default: 720).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    source: int | str = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}", file=sys.stderr)
        sys.exit(1)

    if args.video is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    config = Config()
    detector = PoseDetector(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    analyzer = ExerciseAnalyzer(smoothing_window=config.smoothing_window)
    ui = UIOverlay()

    print("=" * 60)
    print("  AI Fitness Antrenoru & Tekrar Sayaci")
    print("=" * 60)
    print("  Tuslar:")
    _persp_tr = {"side": "yan", "front": "on"}
    for key, entry in EXERCISE_CONFIG.items():
        print(f"    [{key}]  {entry.name} ({_persp_tr.get(entry.perspective, entry.perspective)} gorunum)")
    print("    [R]  Sayaci sifirla")
    print("    [Q]  Cikis")
    print("=" * 60)

    fps_timer = time.perf_counter()
    fps_value: float = 0.0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                if args.video:
                    print("[BILGI] Video dosyasi sona erdi.")
                    break
                print("[UYARI] Kare okunamadi — tekrar deneniyor...")
                continue

            if args.video is None:
                frame = cv2.flip(frame, 1)

            landmarks = detector.process(frame)

            angle_left: Optional[float] = None
            angle_right: Optional[float] = None

            if landmarks is not None:
                angle_left, angle_right = analyzer.update(detector, config)

            frame = ui.render(frame, config, detector, angle_left, angle_right)

            now = time.perf_counter()
            dt = now - fps_timer
            if dt > 0:
                fps_value = 1.0 / dt
            fps_timer = now
            cv2.putText(
                frame, f"FPS: {int(fps_value)}",
                (frame.shape[1] - 130, frame.shape[0] - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA,
            )

            cv2.imshow("AI Fitness Antrenoru", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == ord("Q") or key == 27:
                break
            elif key == ord("r") or key == ord("R"):
                config.reset()
                print(f"[BILGI] {config.exercise.name} icin sayac sifirlandi")
            elif chr(key).isdigit() if key < 128 else False:
                num = int(chr(key))
                if num in EXERCISE_CONFIG:
                    config.select_exercise(num)
                    print(f"[BILGI] Degistirildi: {config.exercise.name}")

    except KeyboardInterrupt:
        print("\n[BILGI] Kullanici tarafindan durduruldu.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("[BILGI] Temizlik tamamlandi. Gorusuruz!")


if __name__ == "__main__":
    main()
