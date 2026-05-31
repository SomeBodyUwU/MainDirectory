class DistanceSmoother:
    def __init__(self, buffer_size=10):
        self.buffer_size = buffer_size
        self.buffer = []

    def get_smoothed_distance(self, raw_distance):
        """
        Додає нове значення в буфер і повертає середнє.
        Не валідні значення (<=0) скидають буфер, щоб старі дані не тягнулися
        у середнє після відновлення трекінгу.
        """
        if raw_distance <= 0:
            self.buffer.clear()
            return 0

        self.buffer.append(raw_distance)

        # Якщо буфер переповнений, видаляємо найстаріше значення
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

        # Рахуємо середнє
        return int(sum(self.buffer) / len(self.buffer))

    def reset(self):
        self.buffer = []