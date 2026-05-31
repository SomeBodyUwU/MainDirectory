import math


class BlinkDetector:
    """
    Детектує ПОВНИЙ ЦИКЛ моргання (закрив → відкрив), а не просто закриті очі.
    Це відсіює фальшиві спрацювання при опусканні погляду чи примружуванні.
    """
    def __init__(self, threshold=0.22, min_closed_frames=1, max_closed_frames=15):
        self.threshold = threshold                 # ratio менше за нього = око закрите
        self.min_closed_frames = min_closed_frames # мінімум кадрів закриття для валідного моргання
        self.max_closed_frames = max_closed_frames # якщо довше — це не моргання (опустив погляд)
        self.eyes_closed = False                   # поточний стан
        self.frames_below = 0                      # скільки кадрів поспіль очі закриті
        self.min_ratio_in_cycle = 1.0              # мінімальний ratio у поточному циклі закриття

    @staticmethod
    def check_eye(lmList, top, bottom, left, right):
        t, b, l, r = lmList[top], lmList[bottom], lmList[left], lmList[right]
        # 3D-дистанція: враховуємо ще й z (глибину). Це компенсує foreshortening,
        # коли голова повернута і горизонталь ока «йде в глибину» кадру.
        v_dist = math.sqrt((t[0]-b[0])**2 + (t[1]-b[1])**2 + (t[2]-b[2])**2)
        h_dist = math.sqrt((l[0]-r[0])**2 + (l[1]-r[1])**2 + (l[2]-r[2])**2)
        if h_dist == 0: return 1.0
        return v_dist / h_dist

    def update(self, lmList):
        """
        Оновлює стан і повертає (blink_completed, ratio, status).
        blink_completed: True ОДИН РАЗ у момент завершення повного циклу.
        status: 'open', 'closing', 'too_long' — для UI.
        """
        left_ratio = self.check_eye(lmList, 159, 145, 33, 133)
        right_ratio = self.check_eye(lmList, 386, 374, 362, 263)
        avg_ratio = (left_ratio + right_ratio) / 2

        blink_completed = False
        status = 'open'

        if avg_ratio < self.threshold:
            # Око закрите
            self.frames_below += 1
            self.eyes_closed = True
            if avg_ratio < self.min_ratio_in_cycle:
                self.min_ratio_in_cycle = avg_ratio
            if self.frames_below > self.max_closed_frames:
                status = 'too_long'  # тримаєш закритими занадто довго → не моргання
            else:
                status = 'closing'
        else:
            # Око відкрите
            if self.eyes_closed:
                # Перехід «закрите → відкрите»: перевіряємо тривалість
                if self.min_closed_frames <= self.frames_below <= self.max_closed_frames:
                    blink_completed = True
                    print(f"[blink] OK  frames={self.frames_below} min_ratio={self.min_ratio_in_cycle:.3f}")
                else:
                    print(f"[blink] SKIP frames={self.frames_below} min_ratio={self.min_ratio_in_cycle:.3f} (поза [{self.min_closed_frames};{self.max_closed_frames}])")
            self.eyes_closed = False
            self.frames_below = 0
            self.min_ratio_in_cycle = 1.0

        return blink_completed, avg_ratio, status

    def reset(self):
        """Скидає стан — викликати при втраті обличчя/користувача."""
        self.eyes_closed = False
        self.frames_below = 0
        self.min_ratio_in_cycle = 1.0
