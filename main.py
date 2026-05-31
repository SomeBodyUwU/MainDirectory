"""
Secure Face Lock — головний цикл системи розумного замка.

Конвеєр обробки кожного кадру з вебкамери:
  1. Знаходимо face mesh (468 точок обличчя) через MediaPipe.
  2. Рахуємо відстань до обличчя за шириною скроня-скроня (pinhole-модель).
  3. Коригуємо відстань на поворот голови (yaw) і згладжуємо її в часі.
  4. Якщо людина в робочій зоні (40-120 см) — розпізнаємо обличчя.
  5. Для відомого обличчя вимагаємо моргання (liveness — захист від фото).
  6. Повний цикл моргання -> відкриваємо замок (Arduino) на кілька секунд.

Керування у вікні: 'q' або ESC — вихід. Метрики сесії експортуються в кінці.
"""
import cv2
import math
import cvzone

# --- ІМПОРТ МОДУЛІВ ---
# Кожен етап конвеєра винесено в окремий клас (single responsibility).
import MethodFocalLength   # px -> см (метод подібних трикутників)
import DistanceSmoother    # ковзне середнє відстані, прибирає тремтіння
import FaceMeshDetector    # MediaPipe Face Mesh: точки обличчя + bbox
import HeadPoseEstimator   # кут повороту голови (yaw) через solvePnP
import BlinkDetector       # детекція повного циклу моргання (liveness)
import DoorController      # керування замком через Arduino / симуляція
import FaceIdentity        # розпізнавання особи (face_recognition / dlib)
from tests.Metrics import metrics  # збір метрик продуктивності для диплому

# --- КОНСТАНТИ ---
IMG_W = 1280       # ширина кадру; впливає на FOCAL_VAL — калібрування під неї
IMG_H = 720        # висота кадру
FOCAL_VAL = 781.25 # фокусна камери в пікселях (калібрувальна константа)

# --- ІНІЦІАЛІЗАЦІЯ ---
cap = cv2.VideoCapture(0)  # 0 = вебкамера за замовчуванням
cap.set(3, IMG_W)          # властивість 3 = CAP_PROP_FRAME_WIDTH
cap.set(4, IMG_H)          # властивість 4 = CAP_PROP_FRAME_HEIGHT

face_detector = FaceMeshDetector.FaceMeshDetector(maxFaces=1)              # один користувач за раз
optics = MethodFocalLength.FocalLengthCalculator(focal_length=FOCAL_VAL)   # вимір відстані
smoother = DistanceSmoother.DistanceSmoother(buffer_size=10)               # середнє по 10 кадрах
recognizer = FaceIdentity.FaceIdentity(path='KnownFaces')                  # база фото у KnownFaces/
door = DoorController.DoorController(open_duration=5)                       # замок відкритий 5 сек
blink_detector = BlinkDetector.BlinkDetector(threshold=0.238)              # поріг EAR "око закрите"
pose_estimator = HeadPoseEstimator.HeadPoseEstimator(img_w=IMG_W, img_h=IMG_H, focal_length=FOCAL_VAL)

try:
    while True:
        metrics.update_fps()  # відмітка часу кадру для розрахунку FPS і latency

        success, img = cap.read()
        if not success: break  # камера від'єдналася / кінець потоку

        img = cv2.flip(img, 1)  # дзеркалимо: рухи на екрані співпадають з реальними
        faces, img = face_detector.find_faces(img, draw=False)
        # face_recognition очікує RGB, а OpenCV дає BGR — конвертуємо один раз.
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        lock_text, lock_color = door.update_state()

        # Дефолти для CSV-рядка цього кадру
        row_face = False
        row_raw = row_smoothed = row_yaw = row_ear = None
        row_blink_state = None
        row_name = None

        if faces:
            face = faces[0]
            x, y, w, h = face['bbox']
            lmList = face['lmList']
            row_face = True
            metrics.record_face()

            # 1. Базова відстань.
            # Точки 234 і 454 — крайні точки на скронях (ліва/права межі обличчя).
            # Відстань між ними в пікселях = видима ширина обличчя.
            x1, y1 = lmList[234][:2]
            x2, y2 = lmList[454][:2]
            w_px = math.hypot(x2 - x1, y2 - y1)  # евклідова відстань у пікселях
            raw_dist = optics.calculate_distance(w_px)
            row_raw = raw_dist

            # 2. Корекція повороту голови.
            # При повороті видима ширина зменшується ~ як cos(yaw), тож множимо
            # сиру відстань на cos(yaw), щоб скомпенсувати "уявне віддалення".
            yaw_angle = pose_estimator.get_yaw_angle(lmList)
            row_yaw = yaw_angle
            correction_factor = math.cos(math.radians(abs(yaw_angle)))
            # Обмежуємо знизу: при сильному повороті (>60°) обличчя все одно
            # майже не виміряти, а cos прямує до 0 і роздув би відстань у нескінченність.
            if correction_factor < 0.5: correction_factor = 0.5

            dist_cm = raw_dist * correction_factor
            dist_cm = smoother.get_smoothed_distance(dist_cm)  # згладжуємо тремтіння
            row_smoothed = dist_cm

            # 3. Логіка взаємодії.
            # 40-120 см — робоча зона: достатньо близько для впевненого
            # розпізнавання, але не впритул. Поза нею нічого не робимо.
            if 40 <= dist_cm <= 120:
                # Поки замок уже відкритий — не чіпаємо розпізнавання/моргання.
                if not door.is_open:
                    name = recognizer.identify(imgRGB, (x, y, w, h))
                    row_name = name
                    metrics.record_identification(name)

                    if name in recognizer.class_names:
                        # Особа знайома -> вимагаємо ПОВНИЙ цикл моргання.
                        # Це liveness-перевірка: статичне фото не моргне.
                        blink_done, ratio, status = blink_detector.update(lmList)
                        row_ear = ratio
                        row_blink_state = status

                        cvzone.putTextRect(img, f'Eye Ratio: {ratio:.2f}', (x, y - 90), scale=1, thickness=1, offset=5)

                        if blink_done:
                            # Знайоме обличчя + підтверджене моргання = доступ.
                            metrics.record_blink()
                            door.open_door(name)
                        elif status == 'closing':
                            cvzone.putTextRect(img, "BLINKING...", (x, y - 60), scale=2, thickness=2, colorR=(255, 165, 0))
                            cvzone.putTextRect(img, f"Hi {name}! BLINK to Open", (x, y - 30), scale=2, thickness=2,
                                               colorR=(200, 200, 0))
                        elif status == 'too_long':
                            cvzone.putTextRect(img, "Open your eyes!", (x, y - 60), scale=2, thickness=2, colorR=(0, 0, 255))
                        else:
                            cvzone.putTextRect(img, f"Hi {name}! BLINK to Open", (x, y - 30), scale=2, thickness=2,
                                               colorR=(200, 200, 0))

                    elif name == "Unknown":
                        # Обличчя є, але в базі немає — скидаємо лічильник моргань.
                        blink_detector.reset()
                        cvzone.putTextRect(img, "Unknown User", (x, y - 30), scale=2, thickness=2, colorR=(0, 0, 255))
                else:
                    # Замок уже відкритий — просто вітаємо, моргати не треба.
                    blink_detector.reset()
                    cvzone.putTextRect(img, "Welcome Home", (x, y - 30), scale=2, thickness=2, colorR=(0, 255, 0))

            elif dist_cm < 40:
                # Ближче 40 см: обличчя обрізається/спотворюється — просимо відійти.
                blink_detector.reset()
                cvzone.putTextRect(img, "TOO CLOSE", (x, y - 30), scale=2, thickness=2, colorR=(0, 0, 255))
            else:
                # Далі 120 см — людина просто проходить повз, нічого не робимо.
                blink_detector.reset()

            # Рамка навколо обличчя (колір = стан замка) і підпис відстані під нею.
            cv2.rectangle(img, (x, y), (x + w, y + h), lock_color, 2)
            cvzone.putTextRect(img, f'{int(dist_cm)} cm', (x, y + h + 35), scale=2, thickness=2)
        else:
            # Обличчя в кадрі немає — скидаємо весь стан, щоб наступна людина
            # починала "з чистого аркуша" (без старої відстані й чужого імені).
            blink_detector.reset()
            smoother.reset()
            recognizer.reset()

        # Інтерфейс статусу замка
        cv2.rectangle(img, (20, 20), (350, 100), (50, 50, 50), cv2.FILLED)
        cv2.putText(img, f"LOCK: {lock_text}", (30, 70), cv2.FONT_HERSHEY_PLAIN, 2.5, lock_color, 3)

        # Поточний FPS у кутку
        cv2.putText(img, f"FPS: {metrics.current_fps():.1f}", (IMG_W - 180, 50),
                    cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)

        cv2.imshow("Secure Face Lock", img)

        # Записуємо рядок метрик цього кадру (піде в CSV для аналізу в дипломі).
        metrics.record_frame_row(
            face_detected=row_face,
            distance_raw_cm=row_raw,
            distance_smoothed_cm=row_smoothed,
            yaw_angle=row_yaw,
            ear_value=row_ear,
            blink_state=row_blink_state,
            identified_name=row_name,
        )

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # q або ESC
            break
except KeyboardInterrupt:
    print("\n[SHUTDOWN] Interrupted by user.")  # Ctrl+C у консолі
finally:
    # finally гарантує коректне завершення навіть при помилці/перериванні:
    # закриваємо замок, відпускаємо камеру й вікна, зберігаємо метрики.
    print("[SHUTDOWN] Cleaning up...")
    door.close()             # закрити замок і звільнити COM-порт
    cap.release()            # відпустити вебкамеру
    cv2.destroyAllWindows()  # закрити вікна OpenCV
    try:
        metrics.export()     # зберегти JSON+CSV зі статистикою сесії
    except Exception as e:
        # Помилка експорту не має валити завершення програми.
        print(f"[METRICS] Помилка експорту: {e}")
