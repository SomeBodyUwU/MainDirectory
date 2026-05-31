import os
import csv
import json
import time
import statistics
from collections import deque
from datetime import datetime


class Metrics:
    """
    Збирає метрики продуктивності системи під час реальної експлуатації:
    час відгуку (моргання → команда замку), час face_encodings(), покадровий
    час обробки, FPS, лічильники подій, сирі/згладжені значення відстані.
    Експорт у JSON + CSV + зведений звіт у консоль.
    """
    def __init__(self, fps_window=30):
        self.session_start = time.perf_counter()
        self.frame_idx = 0
        self._dt_window = deque(maxlen=fps_window)
        self._last_frame_t = None
        self._frame_proc_start = None

        # Час відгуку: blink_completed → arduino.write
        self._latency_start = None
        self.latency_samples_ms = []

        # Тривалість face_encodings()
        self.encoding_samples_ms = []

        # Покадровий час обробки
        self.frame_proc_samples_ms = []

        # Лічильники
        self.faces_detected = 0
        self.identified_counts = {}
        self.blinks_completed = 0
        self.door_opens = 0

        # Per-frame CSV-рядки
        self.csv_rows = []

    # ---------- per-frame ----------
    def update_fps(self):
        """Викликати на початку кожного кадру."""
        now = time.perf_counter()
        if self._last_frame_t is not None:
            dt = now - self._last_frame_t
            if dt > 0:
                self._dt_window.append(dt)
        self._last_frame_t = now
        self._frame_proc_start = now
        # Latency = час обробки кадру, на якому буде ухвалено рішення про
        # відкриття замка. Ставимо точку старту на КОЖЕН кадр — якщо у цьому
        # кадрі спрацює blink_done і викличеться open_door → latency_end()
        # зафіксує саме тривалість обробки цього кадру. У кадрах без рішення
        # таймер просто перезапишеться наступним update_fps().
        self._latency_start = now
        self.frame_idx += 1

    def current_fps(self):
        if not self._dt_window:
            return 0.0
        avg = sum(self._dt_window) / len(self._dt_window)
        return 1.0 / avg if avg > 0 else 0.0

    def record_frame_row(self, face_detected, distance_raw_cm=None,
                         distance_smoothed_cm=None, yaw_angle=None,
                         ear_value=None, blink_state=None,
                         identified_name=None):
        """Викликати в кінці кожного кадру — фіксує покадровий рядок CSV."""
        now = time.perf_counter()
        proc_ms = (now - self._frame_proc_start) * 1000.0 if self._frame_proc_start else 0.0
        self.frame_proc_samples_ms.append(proc_ms)

        self.csv_rows.append({
            'timestamp': round(now - self.session_start, 3),
            'frame_idx': self.frame_idx,
            'face_detected': int(bool(face_detected)),
            'distance_raw_cm': '' if distance_raw_cm is None else round(distance_raw_cm, 2),
            'distance_smoothed_cm': '' if distance_smoothed_cm is None else round(distance_smoothed_cm, 2),
            'yaw_angle': '' if yaw_angle is None else round(yaw_angle, 2),
            'ear_value': '' if ear_value is None else round(ear_value, 4),
            'blink_state': '' if blink_state is None else blink_state,
            'identified_name': '' if identified_name is None else identified_name,
            'frame_processing_ms': round(proc_ms, 2),
        })

    # ---------- події ----------
    def record_face(self):
        self.faces_detected += 1

    def record_identification(self, name):
        self.identified_counts[name] = self.identified_counts.get(name, 0) + 1

    def record_encoding_time(self, ms):
        self.encoding_samples_ms.append(ms)

    def record_blink(self):
        self.blinks_completed += 1

    def record_door_open(self):
        self.door_opens += 1

    def latency_start(self):
        """Ручний рестарт таймера. У штатному режимі НЕ потрібен — старт
        ставиться автоматично у update_fps() на КОЖНОМУ кадрі, тож latency
        дорівнює часу обробки кадру, на якому викликано open_door()."""
        self._latency_start = time.perf_counter()

    def latency_end(self):
        """Кінець таймера: викликати у DoorController.open_door() перед write.
        Фіксує час від початку поточного кадру до моменту відкриття замка."""
        if self._latency_start is not None:
            ms = (time.perf_counter() - self._latency_start) * 1000.0
            self.latency_samples_ms.append(ms)
            self._latency_start = None

    # ---------- експорт ----------
    def export(self, out_dir=None):
        if out_dir is None:
            out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        json_path = os.path.join(out_dir, f'test_results_{ts}.json')
        csv_path = os.path.join(out_dir, f'test_results_{ts}.csv')

        session_duration = time.perf_counter() - self.session_start
        overall_fps = self.frame_idx / session_duration if session_duration > 0 else 0.0

        # FPS min/max за вікнами
        fps_per_window = [1.0 / dt for dt in self._dt_window if dt > 0]
        fps_min = min(fps_per_window) if fps_per_window else 0.0
        fps_max = max(fps_per_window) if fps_per_window else 0.0

        summary = {
            'session_duration_sec': round(session_duration, 2),
            'total_frames': self.frame_idx,
            'overall_fps': round(overall_fps, 2),
            'fps_window_min': round(fps_min, 2),
            'fps_window_max': round(fps_max, 2),
            'latency_ms': self._stats(self.latency_samples_ms),
            'encoding_ms': self._stats(self.encoding_samples_ms),
            'frame_processing_ms': self._stats(self.frame_proc_samples_ms),
            'counters': {
                'faces_detected': self.faces_detected,
                'identified': self.identified_counts,
                'blinks_completed': self.blinks_completed,
                'door_opens': self.door_opens,
            },
        }

        # JSON — повний дамп
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'summary': summary,
                'latency_samples_ms': [round(x, 3) for x in self.latency_samples_ms],
                'encoding_samples_ms': [round(x, 3) for x in self.encoding_samples_ms],
                'frame_processing_samples_ms': [round(x, 3) for x in self.frame_proc_samples_ms],
            }, f, indent=2, ensure_ascii=False)

        # CSV — рядок на кадр
        cols = ['timestamp', 'frame_idx', 'face_detected', 'distance_raw_cm',
                'distance_smoothed_cm', 'yaw_angle', 'ear_value', 'blink_state',
                'identified_name', 'frame_processing_ms']
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in self.csv_rows:
                w.writerow({c: row.get(c, '') for c in cols})

        self._print_summary(summary)
        print(f"[METRICS] JSON: {json_path}")
        print(f"[METRICS] CSV:  {csv_path}")

    @staticmethod
    def _stats(samples):
        if not samples:
            return {'count': 0}
        return {
            'count': len(samples),
            'min': round(min(samples), 2),
            'max': round(max(samples), 2),
            'mean': round(statistics.mean(samples), 2),
            'median': round(statistics.median(samples), 2),
            'std': round(statistics.stdev(samples), 2) if len(samples) > 1 else 0.0,
        }

    def _print_summary(self, s):
        print("\n======== TEST SESSION SUMMARY ========")
        print(f"Тривалість сесії: {s['session_duration_sec']} с ({s['total_frames']} кадри)")
        print(f"Середній FPS: {s['overall_fps']} (мін {s['fps_window_min']}, макс {s['fps_window_max']})")

        lat = s['latency_ms']
        print(f"\nЧас відгуку (моргання → команда):")
        print(f"  Зафіксовано вимірювань: {lat['count']}")
        if lat['count']:
            print(f"  Min: {lat['min']} мс")
            print(f"  Max: {lat['max']} мс")
            print(f"  Mean: {lat['mean']} мс")
            print(f"  Median: {lat['median']} мс")
            print(f"  Std: {lat['std']} мс")

        enc = s['encoding_ms']
        print(f"\nЧас face_encodings() (per call):")
        print(f"  Викликів: {enc['count']}")
        if enc['count']:
            print(f"  Min: {enc['min']} мс, Max: {enc['max']} мс, Mean: {enc['mean']} мс")

        fp = s['frame_processing_ms']
        print(f"\nПокадровий час обробки:")
        print(f"  Кадрів: {fp['count']}")
        if fp['count']:
            print(f"  Min: {fp['min']} мс, Max: {fp['max']} мс, Mean: {fp['mean']} мс, Median: {fp['median']} мс")

        c = s['counters']
        total = s['total_frames']
        print(f"\nПодії:")
        if total:
            pct = round(100 * c['faces_detected'] / total, 1)
            print(f"  Обличчя виявлено: {c['faces_detected']}/{total} кадрів ({pct}%)")
        for name, cnt in c['identified'].items():
            print(f"  Розпізнано \"{name}\": {cnt}")
        print(f"  Моргання зареєстровано: {c['blinks_completed']}")
        print(f"  Замок відкрито: {c['door_opens']} разів")
        print("========================================")


# Модульний синглтон — імпортуй `from Metrics import metrics`
metrics = Metrics()
