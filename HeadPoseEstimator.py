import cv2
import math
import numpy as np


class HeadPoseEstimator:
    """
    Оцінює орієнтацію голови (нам потрібен лише кут YAW — поворот ліворуч/праворуч).

    Навіщо: формула відстані FocalLengthCalculator вважає, що обличчя
    фронтальне. Коли голова повернута, видима ширина «скроня-скроня»
    штучно зменшується -> система думає, що людина далі, ніж насправді.
    Знаючи yaw, у main.py множимо відстань на cos(yaw) і компенсуємо це.

    Як рахуємо: задача PnP (Perspective-n-Point). Беремо 6 опорних точок
    обличчя у 2D (з MediaPipe) і ті ж 6 точок у 3D (узагальнена модель
    голови). cv2.solvePnP знаходить поворот+зсув, які проєктують 3D-модель
    у спостережувані 2D-точки, а з матриці обертання дістаємо yaw.
    """
    def __init__(self, img_w, img_h, focal_length):
        self.w = img_w
        self.h = img_h

        # Матриця камери (pinhole-модель, principal point у центрі)
        self.cam_matrix = np.array([
            [focal_length, 0, img_w / 2],
            [0, focal_length, img_h / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        # Дисторсії немає (вебкамера вже відкоригована драйвером)
        self.dist_matrix = np.zeros((4, 1), dtype=np.float64)

        # 3D точки generic face model у системі координат OpenCV:
        # X — праворуч, Y — ВНИЗ, Z — від камери. Одиниці: мм.
        # Знак Y протилежний "анатомічному вгору", тому підборіддя має +Y.
        self.model_points = np.array([
            (0.0,    0.0,    0.0),     # 1   - кінчик носа
            (0.0,  330.0,  -65.0),     # 199 - підборіддя
            (-225.0, -170.0, -135.0),  # 33  - зовнішній кут лівого ока
            (225.0, -170.0, -135.0),   # 263 - зовнішній кут правого ока
            (-150.0, 150.0, -125.0),   # 61  - лівий кут рота
            (150.0, 150.0, -125.0)     # 291 - правий кут рота
        ], dtype=np.float64)

    def get_yaw_angle(self, lmList):
        """
        Повертає тільки кут YAW (поворот ліворуч-праворуч) у градусах.
        """
        # 2D точки з MediaPipe (порядок ВАЖЛИВИЙ — має збігатися з model_points)
        image_points = np.array([
            lmList[1][:2],
            lmList[199][:2],
            lmList[33][:2],
            lmList[263][:2],
            lmList[61][:2],
            lmList[291][:2]
        ], dtype=np.float64)

        success, rotation_vector, _ = cv2.solvePnP(
            self.model_points,
            image_points,
            self.cam_matrix,
            self.dist_matrix,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0

        rmat, _ = cv2.Rodrigues(rotation_vector)

        # Пряме витягання yaw з матриці обертання (без RQDecomp3x3 та її розривів).
        # Yaw = обертання навколо осі Y.
        sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        yaw_rad = math.atan2(-rmat[2, 0], sy)
        return math.degrees(yaw_rad)