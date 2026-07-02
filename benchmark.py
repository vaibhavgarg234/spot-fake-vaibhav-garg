import glob
import platform
import sys
import time

from predict import predict

N_REPEATS_SINGLE = 30


def main():
    args = sys.argv[1:]
    if not args:
        print("Usage: python benchmark.py <images...>")
        sys.exit(1)

    paths = []
    for a in args:
        paths.extend(glob.glob(a))
    if not paths:
        print("No images matched.")
        sys.exit(1)

    if len(paths) == 1:
        paths = paths * N_REPEATS_SINGLE

    # warm-up (first call pays for numpy/opencv import & cache warm-up)
    predict(paths[0])

    times = []
    for p in paths:
        t0 = time.perf_counter()
        predict(p)
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    n = len(times)
    print(f"Device: {platform.processor() or platform.machine()} "
          f"({platform.system()} {platform.machine()})")
    print(f"Images: {n}")
    print(f"Mean latency:   {sum(times)/n:.2f} ms")
    print(f"Median latency: {times[n//2]:.2f} ms")
    print(f"p95 latency:    {times[int(n*0.95)]:.2f} ms")
    print(f"Min / Max:      {times[0]:.2f} / {times[-1]:.2f} ms")


if __name__ == "__main__":
    main()
