import cv2
import mediapipe as mp
import math

class FaceMeshDetector:
    """
    Знаходить face mesh (сітку точок обличчя) через бібліотеку MediaPipe.
    Повертає координати точок у ПІКСЕЛЯХ і обмежувальну рамку (bbox) обличчя.

    Це обгортка над mediapipe.solutions.face_mesh, що зводить її вихід до
    зручного формату: список [x, y, z] для кожної з 468 точок + bbox + центр.
    """

    def __init__(self, staticMode=False, maxFaces=1, refineLandmarks=False, minDetectionCon=0.5, minTrackCon=0.5):
        """
        :param staticMode: статичний режим — детекція на КОЖНОМУ кадрі (повільніше);
                           False = трекінг між кадрами (швидше, для відео).
        :param maxFaces: максимальна кількість облич для пошуку.
        :param refineLandmarks: уточнювати точки навколо очей і губ
                                (додає деталізації, точок стає 478).
        :param minDetectionCon: мінімальна впевненість детекції (0..1).
        :param minTrackCon: мінімальна впевненість трекінгу (0..1).
        """
        self.staticMode = staticMode
        self.maxFaces = maxFaces
        self.refineLandmarks = refineLandmarks
        self.minDetectionCon = minDetectionCon
        self.minTrackCon = minTrackCon

        # Ініціалізація MediaPipe Face Mesh
        self.mpFaceMesh = mp.solutions.face_mesh
        # refine_landmarks=True дає значно кращу деталізацію очей і губ
        self.faceMesh = self.mpFaceMesh.FaceMesh(static_image_mode=self.staticMode,
                                                 max_num_faces=self.maxFaces,
                                                 refine_landmarks=self.refineLandmarks,
                                                 min_detection_confidence=self.minDetectionCon,
                                                 min_tracking_confidence=self.minTrackCon)

        self.mpDraw = mp.solutions.drawing_utils
        # Стиль малювання точок і ліній сітки (зелений, тонкий)
        self.drawSpecCircle = self.mpDraw.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)
        self.drawSpecLine = self.mpDraw.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)
        self.lmList = []

    def find_faces(self, img, draw=True):
        """
        Знаходить face mesh у BGR-зображенні.
        :param img: кадр, у якому шукаємо обличчя.
        :param draw: чи малювати сітку й рамку поверх зображення.
        :return: (список облич, оброблений кадр).
                 Кожне обличчя — dict із 'lmList', 'bbox', 'center'.
        """
        # MediaPipe працює з RGB, а OpenCV дає BGR — конвертуємо.
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.faceMesh.process(imgRGB)
        allFaces = []
        h, w, c = img.shape

        if self.results.multi_face_landmarks:
            for faceLms in self.results.multi_face_landmarks:
                myFace = {}
                ## lmList (список точок обличчя)
                mylmList = []
                xList = []
                yList = []

                # Проходимо всі 468 точок обличчя
                for id, lm in enumerate(faceLms.landmark):
                    # MediaPipe віддає нормовані координати (0..1) —
                    # переводимо у пікселі. z масштабуємо шириною, як це
                    # робить MediaPipe (z приблизно в тих же одиницях, що x).
                    px, py, pz = int(lm.x * w), int(lm.y * h), int(lm.z * w)
                    mylmList.append([px, py, pz])
                    xList.append(px)
                    yList.append(py)

                ## bbox (обмежувальна рамка) — за крайніми точками обличчя
                xmin, xmax = min(xList), max(xList)
                ymin, ymax = min(yList), max(yList)
                boxW, boxH = xmax - xmin, ymax - ymin
                bbox = xmin, ymin, boxW, boxH
                # Центр рамки (знадобиться, наприклад, для трекінгу)
                cx, cy = bbox[0] + (bbox[2] // 2), \
                         bbox[1] + (bbox[3] // 2)

                myFace["lmList"] = mylmList
                myFace["bbox"] = bbox
                myFace["center"] = (cx, cy)
                allFaces.append(myFace)

                ## малювання (лише для відладки/демонстрації)
                if draw:
                    # Малюємо сітку обличчя
                    self.mpDraw.draw_landmarks(image=img,
                                               landmark_list=faceLms,
                                               connections=self.mpFaceMesh.FACEMESH_TESSELATION,
                                               landmark_drawing_spec=self.drawSpecCircle,
                                               connection_drawing_spec=self.drawSpecLine)
                    # Малюємо рамку навколо обличчя (з відступом 20 px)
                    cv2.rectangle(img, (bbox[0] - 20, bbox[1] - 20),
                                  (bbox[0] + bbox[2] + 20, bbox[1] + bbox[3] + 20),
                                  (255, 0, 255), 2)

        return allFaces, img

    def findDistance(self, p1, p2, img=None, color=(255, 0, 255), scale=5):
        """
        Рахує відстань між двома точками (x1,y1) і (x2,y2) у пікселях.
        Універсальний помічник; за бажанням малює точки й лінію між ними.
        """
        x1, y1 = p1
        x2, y2 = p2
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2   # середина відрізка
        length = math.hypot(x2 - x1, y2 - y1)     # евклідова довжина
        if img is not None:
            cv2.circle(img, (x1, y1), scale, color, cv2.FILLED)
            cv2.circle(img, (x2, y2), scale, color, cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), color, max(1, scale // 3))
            cv2.circle(img, (cx, cy), scale, color, cv2.FILLED)

        return length, img


def main():
    """Самостійний демо-запуск модуля: показує сітку обличчя й відстань між губами."""
    cap = cv2.VideoCapture(0)
    # Ініціалізація детектора.
    # refineLandmarks=True додає деталізації очам і губам (точок стає 478).
    detector = FaceMeshDetector(maxFaces=2, refineLandmarks=True, minDetectionCon=0.5, minTrackCon=0.5)

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to capture image")
            break

        # Знаходимо обличчя й малюємо сітку
        faces, img = detector.find_faces(img, draw=True)

        if faces:
            # Беремо перше знайдене обличчя
            face1 = faces[0]
            lmList1 = face1["lmList"]

            # --- Приклад: відстань між губами ---
            # Точка 13: центр верхньої губи
            # Точка 14: центр нижньої губи
            # lmList1[id][0:2] бере лише x і y, ігноруючи z.

            # Переконуємось, що точок достатньо, перш ніж звертатись за індексом
            if len(lmList1) > 14:
                upper_lip_point = lmList1[13][0:2]
                lower_lip_point = lmList1[14][0:2]

                # Рахуємо й малюємо відстань між губами (ступінь відкриття рота)
                length, img = detector.findDistance(upper_lip_point, lower_lip_point, img, color=(0, 255, 255), scale=3)
                print(f"Mouth Opening Distance: {int(length)}")

        cv2.imshow("Face Mesh Image", img)
        # Вихід по натисканню 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()