import os
import matplotlib.pyplot as plt
import numpy as np
import math

DATA_DIR = "data"
PLOT_DIR = "plots"


def closest_factors(n):
    a = int(math.sqrt(n))
    while n % a != 0:
        a -= 1
    return (a, n // a)


def csv_to_heatmap(names):
    arrs = [np.loadtxt(f"{DATA_DIR}/{name}.csv", delimiter=",") for name, _ti in names]
    minval = min(map(lambda arr: arr.min(), arrs))
    maxval = max(map(lambda arr: arr.max(), arrs))
    grid_ncol, grid_nrow = closest_factors(len(names))
    fig, axes = plt.subplots(
        nrows=grid_nrow,
        ncols=grid_ncol,
        sharex=True,
        sharey=True,
        constrained_layout=True,
        figsize=(4 * grid_ncol, 4 * grid_nrow),
    )
    plots = []
    rnum, cnum = 0, 0
    for i, (_name, time_iter) in enumerate(names):
        plots.append(
            axes[rnum][cnum].imshow(np.flip(arrs[i], axis=0), cmap="plasma", vmin=minval, vmax=maxval)
        )
        axes[rnum][cnum].title.set_text(f"Time Iteration: {time_iter}")
        cnum += 1
        if cnum >= grid_ncol:
            cnum = 0
            rnum += 1
    fig.colorbar(plots[0], ax=axes, location="top")
    plt.savefig(f"{PLOT_DIR}/plot.png")
    plt.clf()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    list_of_files = [os.path.splitext(f)[0] for f in os.listdir(DATA_DIR)]
    list_of_files = [(f, int(f.split("_")[-1])) for f in list_of_files]
    list_of_files = sorted(list_of_files, key=lambda ft: ft[1])
    csv_to_heatmap(list_of_files)


if __name__ == "__main__":
    main()
