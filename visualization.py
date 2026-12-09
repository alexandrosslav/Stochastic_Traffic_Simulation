import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle



def animate_simulation(highway, results, start_time=0, end_time=float("inf")):

    fig, ax = plt.subplots(figsize=(20, 5.5))

    ax.set_xlim(highway.start, highway.end)
    ax.set_ylim(-3.0, 3.8)

    # Three highway lanes approach the merge; the ramp adds a fourth lane.
    ax.fill_between(
        [highway.start, highway.entrance],
        0.5, 3.5,
        color="lightgray"
    )
    ax.fill_between(
        [highway.entrance, highway.exit],
        -0.5, 3.5,
        color="lightgray"
    )

    ramp_progress = np.linspace(0, 1, 100)
    ramp_x = highway.start + (highway.entrance - highway.start) * ramp_progress
    ramp_curve = ramp_progress ** 2 * (3 - 2 * ramp_progress)
    ramp_center = -2 * (1 - ramp_curve)
    ramp_outer = ramp_center - 0.5
    ramp_inner = ramp_center + 0.5
    ax.fill_between(ramp_x, ramp_outer, ramp_inner, color="lightgray")
    ax.plot(ramp_x, ramp_outer, color="black")
    ax.plot(ramp_x, ramp_inner, color="black")

    ax.hlines(
        [0.5, 3.5],
        highway.start, highway.entrance,
        color="black"
    )

    ax.hlines(
        [1.5, 2.5],
        highway.start, highway.entrance,
        color="white", linestyle="--"
    )

    ax.hlines(
        [-0.5, 3.5],
        highway.entrance, highway.exit,
        color="black"
    )

    ax.hlines(
        [0.5, 1.5, 2.5],
        highway.entrance, highway.exit,
        color="white", linestyle="--"
    )

    split_x = np.linspace(highway.exit, highway.end, 100)
    ramp_outer = [highway.lane_center(0, x) - 0.5 for x in split_x]
    ramp_divider = [
        (highway.lane_center(0, x) + highway.lane_center(1, x)) / 2
        for x in split_x
    ]
    ramp_inner = [highway.lane_center(1, x) + 0.5 for x in split_x]
    ax.fill_between(split_x, ramp_outer, ramp_inner, color="lightgray")
    ax.fill_between(split_x, 1.5, 3.5, color="lightgray")

    ax.plot(split_x, ramp_outer, color="black")
    ax.plot(split_x, ramp_inner, color="black")
    ax.plot(split_x, ramp_divider, color="white", linestyle="--")
    ax.hlines([1.5, 3.5], highway.exit, highway.end, color="black")
    ax.hlines(2.5, highway.exit, highway.end, color="white", linestyle="--")

    # Mark where the four-lane weaving section divides into two routes.
    ax.axvline(highway.entrance, linestyle=":", color="green")
    ax.axvline(highway.exit, linestyle=":", color="red")

    ax.set_yticks([])
    ax.set_xlabel("Position (m)")

    colors = {
        "through": "royalblue",
        "entering": "forestgreen",
        "exiting": "darkorange"
    }

    # Legend
    for route, color in colors.items():
        ax.plot([], [], color=color, linewidth=5, label=route)

    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

    car_width = 0.55
    car_patches = []

    title = ax.set_title("")

    def update(frame):
        t, vehicles, waiting = frame

        # Remove rectangles from previous frame
        for patch in car_patches:
            patch.remove()

        car_patches.clear()

        # Draw vehicles at their actual longitudinal size
        for x, lane, route, length in vehicles:

            car = Rectangle(
                (x - length, lane - car_width / 2),
                length,
                car_width,
                facecolor=colors[route],
                edgecolor="none"
            )

            ax.add_patch(car)
            car_patches.append(car)

        title.set_text(
            f"Time: {t:.1f} s | "
            f"Active: {len(vehicles)} | "
            f"Waiting: {waiting}"
        )

        return (*car_patches, title)

    selected_frames = [
            frame for frame in results["frames"]
            if start_time <= frame[0] <= end_time
        ]

    anim = FuncAnimation(
        fig,
        update,
        frames=selected_frames,
        interval=100,
        blit=False,
        repeat=False
    )

    plt.close(fig)

    return anim


def rolling_average(values, window):
    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )

