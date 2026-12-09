import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle



def animate_simulation(highway, results, start_time=0, end_time=float("inf")):

    fig, ax = plt.subplots(figsize=(20, 3))

    ax.set_xlim(highway.start, highway.end)
    ax.set_ylim(-0.7, 2.7)

    # Permanent highway lanes
    ax.axhspan(0.5, 2.5, color="lightgray")

    ax.hlines(
        [0.5, 2.5],
        highway.start, highway.end,
        color="black"
    )

    ax.hlines(
        1.5, highway.start, highway.end,
        color="white", linestyle="--"
    )

    # Auxiliary lane
    ax.fill_between(
        [highway.entrance, highway.exit],
        -0.5, 0.5,
        color="lightgray"
    )

    ax.hlines(
        0.5, highway.entrance, highway.exit,
        color="white", linestyle="--"
    )

    ax.hlines(
        -0.5, highway.entrance, highway.exit,
        color="black"
    )

    ax.axvline(highway.entrance, linestyle=":", color="green")
    ax.axvline(highway.exit, linestyle=":", color="red")

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Lane 0", "Lane 1", "Lane 2"])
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

