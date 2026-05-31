class FocalLengthCalculator:
    """
    Рахує відстань від камери до обличчя за методом подібних трикутників
    (модель камери-обскури, pinhole).

    Ідея: реальна ширина обличчя (width_cm) у світі та її ширина на кадрі
    в пікселях (distance_px) пов'язані через фокусну відстань камери:

        distance_px / focal_length = width_cm / distance_cm
        =>  distance_cm = (focal_length * width_cm) / distance_px

    Що далі обличчя — то менше пікселів воно займає, тому відстань
    обернено пропорційна ширині в пікселях.
    """
    def __init__(self, focal_length=781.25, width_cm=16.0):
        # focal_length — фокусна відстань камери В ПІКСЕЛЯХ. Це не фізичні мм,
        # а калібрувальна константа під конкретну камеру та роздільність.
        # Отримана експериментально: обличчя відомої ширини на відомій
        # відстані -> focal = (px * dist_cm) / width_cm.
        self.focal_length = focal_length
        # width_cm — середня ширина людського обличчя (скроня-скроня), ~16 см.
        # Еталон, відносно якого перераховуємо пікселі в сантиметри.
        self.width_cm = width_cm

    def calculate_distance(self, distance_px):
        # distance_px — виміряна на кадрі ширина обличчя в пікселях.
        if distance_px > 0:
            distance_cm = (self.focal_length * self.width_cm) / distance_px
            return int(distance_cm)
        # 0 пікселів = обличчя не виміряне; повертаємо 0, щоб не ділити на нуль.
        return 0