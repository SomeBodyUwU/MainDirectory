import time
import serial

from tests.Metrics import metrics


class DoorController:
    """
    Управляє електронним замком через Arduino по серійному порту.
    Відправляє b'1' для відкриття, b'0' для закриття.
    Якщо Arduino не підключена — працює в режимі симуляції (логи в консоль).
    """
    def __init__(self, open_duration=5, port='COM3'):
        self.is_open = False
        self.unlock_time = 0
        self.open_duration = open_duration

        try:
            # Налаштовуємо порт.
            self.arduino = serial.Serial(port, 9600, timeout=1)
            time.sleep(2)  # Чекаємо 2 сек, поки Arduino перезавантажиться
            print(f"Успішно підключено до Arduino на {port}")
        except Exception as e:
            self.arduino = None
            print(f"Помилка: Arduino не знайдено на {port}. Працюємо в режимі симуляції.")

    def open_door(self, user_name):
        if not self.is_open:
            self.is_open = True
            self.unlock_time = time.time()
            print(f"[ACCESS GRANTED] Door opened for: {user_name}")
            # Фіксуємо latency ДО запису байту, щоб виключити серійні затримки
            metrics.latency_end()
            metrics.record_door_open()
            if self.arduino:
                self.arduino.write(b'1')

    def update_state(self):
        if self.is_open:
            elapsed = time.time() - self.unlock_time
            remaining = int(self.open_duration - elapsed)
            if elapsed > self.open_duration:
                self.is_open = False
                print("[LOCK] Door locked.")
                if self.arduino:
                    self.arduino.write(b'0')
                return "LOCKED", (0, 0, 255)
            else:
                return f"OPEN ({remaining}s)", (0, 255, 0)
        return "LOCKED", (0, 0, 255)

    def close(self):
        """Безпечно закриває замок і відпускає COM-порт."""
        if self.arduino:
            try:
                if self.is_open:
                    self.arduino.write(b'0')
                    time.sleep(0.1)  # дамо Arduino отримати команду до закриття порту
                self.arduino.close()
                print("[SHUTDOWN] Serial port closed.")
            except Exception as e:
                print(f"[SHUTDOWN] Помилка при закритті порту: {e}")
            finally:
                self.arduino = None
