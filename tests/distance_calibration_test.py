"""
Режим калібрування / валідації вимірювання відстані.

Запуск з кореня MainDirectory:
    python tests/distance_calibration_test.py

На екрані відображаються: сира відстань (без корекції), кут yaw,
скоригована (D * cos(yaw)) відстань. Користувач натискає 'S' — у
консолі підказка "Enter real distance in cm:" — вводить реальну
відстань (рулетка), і запис додається у CSV.

CSV-колонки: real_cm, raw_cm, yaw_angle, corrected_cm.

Призначено для збору таблиці у розділ 6.2.4 диплому:
  - Без повороту голови: 40, 60, 80, 100, 120 см
  - На фіксованих 60 см: повороти 0°, 15°, 30°, 45°, 60°
"""
import os
import sys
import csv
import math
import cv2
from datetime import datetime

# Дозволяємо імпортувати проєктні модулі з MainDirectory/ при запуску
# скрипта будь-як: `python tests/distance_calibration_test.py`, з самої
# теки tests/, або з IDE.
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import MethodFocalLength
import FaceMeshDetector
import HeadPoseEstimator


IMG_W = 1280
IMG_H = 720
FOCAL_VAL = 781.25

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_FILE = os.path.join(RESULTS_DIR,
                        f'distance_calibration_{datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.csv')


def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, IMG_W)
    cap.set(4, IMG_H)

    face_detector = FaceMeshDetector.FaceMeshDetector(maxFaces=1)
    optics = MethodFocalLength.FocalLengthCalculator(focal_length=FOCAL_VAL)
    pose_estimator = HeadPoseEstimator.HeadPoseEstimator(img_w=IMG_W, img_h=IMG_H, focal_length=FOCAL_VAL)

    samples = []
    # Створюємо CSV із заголовком одразу, дописуємо кожен запис інкрементально
    write_header = not os.path.exists(OUT_FILE)
    with open(OUT_FILE, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(['real_cm', 'raw_cm', 'yaw_angle', 'corrected_cm'])

    last = {'raw': None, 'yaw': None, 'corrected': None}

    print("\n[CALIBRATION] S — зафіксувати, Q/ESC — вийти.\n")

    try:
        while True:
            success, img = cap.read()
            if not success: break
            img = cv2.flip(img, 1)
            faces, img = face_detector.find_faces(img, draw=False)

            if faces:
                face = faces[0]
                lmList = face['lmList']
                x1, y1 = lmList[234][:2]
                x2, y2 = lmList[454][:2]
                w_px = math.hypot(x2 - x1, y2 - y1)
                raw_dist = optics.calculate_distance(w_px)

                yaw_angle = pose_estimator.get_yaw_angle(lmList)
                correction_factor = math.cos(math.radians(abs(yaw_angle)))
                if correction_factor < 0.5: correction_factor = 0.5
                corrected = raw_dist * correction_factor

                last['raw'] = raw_dist
                last['yaw'] = yaw_angle
                last['corrected'] = corrected

                cv2.putText(img, f"raw:       {raw_dist:6.2f} cm", (20, 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
                cv2.putText(img, f"yaw:       {yaw_angle:6.2f} deg", (20, 90),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
                cv2.putText(img, f"corrected: {corrected:6.2f} cm", (20, 130),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)
            else:
                cv2.putText(img, "no face", (20, 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)

            cv2.putText(img, f"samples: {len(samples)}  [S=save, Q=quit]",
                        (20, IMG_H - 30), cv2.FONT_HERSHEY_PLAIN, 1.5, (255, 255, 255), 2)

            cv2.imshow("Distance Calibration", img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if key == ord('s') or key == ord('S'):
                if last['raw'] is None:
                    print("[!] Обличчя не виявлено — нічого фіксувати.")
                    continue
                try:
                    real_str = input(f"Enter real distance in cm (raw={last['raw']:.2f}, yaw={last['yaw']:.2f}): ")
                    real_cm = float(real_str.strip().replace(',', '.'))
                except (ValueError, KeyboardInterrupt):
                    print("[!] Невалідне значення — пропускаємо.")
                    continue
                row = [round(real_cm, 2), round(last['raw'], 2),
                       round(last['yaw'], 2), round(last['corrected'], 2)]
                samples.append(row)
                with open(OUT_FILE, 'a', newline='', encoding='utf-8') as f:
                    csv.writer(f).writerow(row)
                err_raw = last['raw'] - real_cm
                err_corr = last['corrected'] - real_cm
                print(f"  saved: real={real_cm} | err_raw={err_raw:+.2f} | err_corrected={err_corr:+.2f}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[CALIBRATION] Записів: {len(samples)} → {OUT_FILE}")


if __name__ == '__main__':
    main()
