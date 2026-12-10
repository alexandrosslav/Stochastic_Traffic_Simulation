import tempfile
import unittest
from pathlib import Path

from matplotlib.animation import PillowWriter
from PIL import Image, ImageChops

from models import Highway
from render_simulation_gifs import select_frames
from visualization import animate_simulation


class AnimationTests(unittest.TestCase):
    def test_equal_simulated_time_sampling_for_different_time_steps(self):
        fine = [(i / 2, [], 0) for i in range(13)]
        coarse = [(float(i), [], 0) for i in range(7)]
        for frames in (fine, coarse):
            selected = select_frames(frames, start=2, end=5, interval=1)
            self.assertEqual([frame[0] for frame in selected], [2, 3, 4, 5])
        with self.assertRaises(ValueError):
            select_frames(fine, start=0, end=5, interval=0)

    def test_saves_animated_gif(self):
        frames = [
            (0.0, [(0, 1, "through", 4.5, 1.8)], 0),
            (1.0, [(100, 1, "through", 4.5, 1.8)], 1),
            (2.0, [(200, 1, "through", 4.5, 1.8)], 2),
        ]
        animation = animate_simulation(
            Highway(), {"frames": frames}, scenario_label="Test scenario"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "traffic.gif"
            animation.save(path, writer=PillowWriter(fps=2), dpi=30)
            with Image.open(path) as image:
                self.assertEqual(image.n_frames, 3)
                first = image.convert("RGB")
                image.seek(1)
                self.assertIsNotNone(
                    ImageChops.difference(first, image.convert("RGB")).getbbox()
                )


if __name__ == "__main__":
    unittest.main()
