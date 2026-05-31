import os
import time
import cv2
import numpy as np
import face_recognition

from tests.Metrics import metrics


class FaceIdentity:
    """
    Розпізнає обличчя через face_recognition (dlib).
    Розпізнавання — дороге (50-150 мс/кадр), тому викликаємо РАЗ НА N КАДРІВ
    і кешуємо ім'я, поки користувач залишається в кадрі.
    """
    def __init__(self, path='KnownFaces', recognize_every_n=10):
        self.path = path
        self.known_encodings = []
        self.class_names = []
        self.recognize_every_n = recognize_every_n
        self._frame_counter = 0
        self._cached_name = "Unknown"
        self.load_encodings()

    def load_encodings(self):
        if not os.path.exists(self.path):
            os.makedirs(self.path)
            return
        images_list = os.listdir(self.path)
        print("Loading faces...")
        for cl in images_list:
            img = cv2.imread(f'{self.path}/{cl}')
            if img is None: continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encs = face_recognition.face_encodings(img)
            if encs:
                self.known_encodings.append(encs[0])
                self.class_names.append(os.path.splitext(cl)[0])
        print(f"Loaded: {self.class_names}")

    def identify(self, img_rgb, bbox):
        """
        Повертає ім'я для bbox. Реальне розпізнавання запускається раз на
        recognize_every_n кадрів — між викликами повертає закешоване ім'я.
        """
        # На першому кадрі (counter == 0) ОБОВ'ЯЗКОВО розпізнаємо одразу,
        # щоб не показувати "Unknown" перші 10 кадрів після появи обличчя.
        if self._frame_counter % self.recognize_every_n == 0:
            self._cached_name = self._do_identify(img_rgb, bbox)
        self._frame_counter += 1
        return self._cached_name

    def _do_identify(self, img_rgb, bbox):
        x, y, w, h = bbox
        # Обмежуємо координати межами кадру
        h_img, w_img, _ = img_rgb.shape
        top, bottom = max(0, y), min(h_img, y + h)
        left, right = max(0, x), min(w_img, x + w)

        face_locs = [(top, right, bottom, left)]
        _t0 = time.perf_counter()
        encs = face_recognition.face_encodings(img_rgb, face_locs)
        metrics.record_encoding_time((time.perf_counter() - _t0) * 1000.0)

        name = "Unknown"
        if encs:
            matches = face_recognition.compare_faces(self.known_encodings, encs[0], tolerance=0.6)
            dists = face_recognition.face_distance(self.known_encodings, encs[0])
            if len(dists) > 0:
                match_index = np.argmin(dists)
                if matches[match_index]:
                    name = self.class_names[match_index]
        return name

    def reset(self):
        """Скидає кеш — викликати при втраті обличчя, щоб наступний користувач
        одразу пройшов нове розпізнавання, а не отримав закешоване ім'я попереднього."""
        self._frame_counter = 0
        self._cached_name = "Unknown"
