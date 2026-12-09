"""Interactive desktop entry point using Tkinter file dialog and OpenCV SAM GUI."""

from __future__ import annotations

from tkinter import Tk
from tkinter.filedialog import askopenfilename

from silhouette_svg.pipeline.runner import run_pipeline


def select_image() -> str:
    """Open a native file picker and return the selected image path."""
    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    image_path = askopenfilename(
        title="Select image",
        filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not image_path:
        raise ValueError("No image selected.")
    return image_path


def main() -> None:
    """Launch desktop interactive vectorization flow and save intermediate debug outputs."""
    image_path = select_image()
    svg_path, _ = run_pipeline(
        image_path,
        interactive=True,
        save_intermediates=True,
    )
    print(f"SVG saved to: {svg_path}")


if __name__ == "__main__":
    main()
