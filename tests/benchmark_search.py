"""
Бенчмарк часу лінійного пошуку у "базі" відомих облич.
Запускається окремо, без камери і Arduino, з кореня MainDirectory:

    python tests/benchmark_search.py

Генерує синтетичні 128-вимірні вектори (як face_recognition encodings),
міряє час compare_faces + face_distance + argmin для баз 2, 10, 100,
1000, 10000 осіб. Результат — у tests/results/benchmark_search_results.txt.

Це обґрунтовує твердження, що до ~10000 користувачів лінійний
пошук не є вузьким місцем системи.
"""
import os
import time
import statistics
import numpy as np
import face_recognition


DB_SIZES = [2, 10, 100, 1000, 10000]
ITERATIONS = 1000
DIM = 128
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
OUT_FILE = os.path.join(RESULTS_DIR, 'benchmark_search_results.txt')


def bench_one(db_size, iterations):
    rng = np.random.default_rng(seed=42 + db_size)
    db = [rng.random(DIM).astype(np.float64) for _ in range(db_size)]
    samples_ms = []

    for _ in range(iterations):
        query = rng.random(DIM).astype(np.float64)
        t0 = time.perf_counter()
        matches = face_recognition.compare_faces(db, query, tolerance=0.6)
        dists = face_recognition.face_distance(db, query)
        if len(dists) > 0:
            idx = int(np.argmin(dists))
            _ = matches[idx]
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        'db_size': db_size,
        'iterations': iterations,
        'min_ms': min(samples_ms),
        'max_ms': max(samples_ms),
        'mean_ms': statistics.mean(samples_ms),
        'median_ms': statistics.median(samples_ms),
        'std_ms': statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0,
    }


def main():
    print(f"Лінійний пошук face_recognition: {ITERATIONS} ітерацій на розмір бази\n")
    header = f"{'DB size':>10} | {'min, ms':>10} | {'mean, ms':>10} | {'median, ms':>11} | {'max, ms':>10} | {'std, ms':>10}"
    sep = '-' * len(header)
    print(header)
    print(sep)

    results = []
    for n in DB_SIZES:
        r = bench_one(n, ITERATIONS)
        results.append(r)
        print(f"{r['db_size']:>10} | {r['min_ms']:>10.3f} | {r['mean_ms']:>10.3f} | "
              f"{r['median_ms']:>11.3f} | {r['max_ms']:>10.3f} | {r['std_ms']:>10.3f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_FILE, 'w', encoding='utf-8') as f:
        f.write(f"Бенчмарк лінійного пошуку у базі облич\n")
        f.write(f"Кількість ітерацій на розмір: {ITERATIONS}\n")
        f.write(f"Вимір синтетичних 128-вимірних векторів через face_recognition.\n\n")
        f.write(header + '\n')
        f.write(sep + '\n')
        for r in results:
            f.write(f"{r['db_size']:>10} | {r['min_ms']:>10.3f} | {r['mean_ms']:>10.3f} | "
                    f"{r['median_ms']:>11.3f} | {r['max_ms']:>10.3f} | {r['std_ms']:>10.3f}\n")

    print(f"\nЗбережено: {OUT_FILE}")


if __name__ == '__main__':
    main()
