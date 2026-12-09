"""Interactive dataset builder using SAM to curate paired training images."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import numpy as np

from silhouette_svg.config import settings
from silhouette_svg.pipeline.segmentation import (
    clean_mask,
    combine_masks,
    load_sam,
    resize_image,
)


def load_last_index(state_file: Path = settings.state_file) -> int:
    if state_file.exists():
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return int(data.get("last_index", 0))
    return 0


def save_last_index(index: int, state_file: Path = settings.state_file) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({"last_index": index}), encoding="utf-8")


def ask_start_index() -> int:
    last = load_last_index()
    next_auto = last + 1

    dialog = tk.Tk()
    dialog.title("Start dataset builder")
    dialog.resizable(False, False)
    dialog.geometry("340x160")

    tk.Label(dialog, text=f"Last saved index: {last}", font=("Arial", 10)).pack(pady=(16, 4))
    tk.Label(dialog, text="Start from (leave empty to continue):", font=("Arial", 10)).pack()

    entry = tk.Entry(dialog, font=("Arial", 12), justify="center", width=10)
    entry.pack(pady=6)

    result = [next_auto]

    def on_continue() -> None:
        result[0] = next_auto
        dialog.destroy()

    def on_custom() -> None:
        value = entry.get().strip()
        result[0] = int(value) if value.isdigit() and int(value) > 0 else next_auto
        dialog.destroy()

    btn_frame = tk.Frame(dialog)
    btn_frame.pack(pady=8)
    tk.Button(btn_frame, text=f"Continue from {next_auto}", command=on_continue, width=18).pack(
        side="left", padx=6
    )
    tk.Button(btn_frame, text="Use entered number", command=on_custom, width=18).pack(
        side="left", padx=6
    )

    dialog.mainloop()
    return result[0]


def get_next_save_index(output_dir: Path) -> int:
    index = 1
    while (output_dir / f"imagen_{index}.png").exists():
        index += 1
    return index


def load_image_pair(index: int) -> tuple[np.ndarray, np.ndarray]:
    input_path = settings.input_seg_dir / f"foto{index}.png"
    output_path = settings.output_seg_dir / f"foto{index}.png"

    img_input = cv2.imread(str(input_path))
    img_output = cv2.imread(str(output_path))

    if img_input is None:
        raise FileNotFoundError(f"Input segmentation image not found: {input_path}")
    if img_output is None:
        raise FileNotFoundError(f"Output target image not found: {output_path}")

    print(f"Loaded pair: foto{index}.png")
    return img_input, img_output


def main() -> None:
    start_from = ask_start_index()
    print(f"Starting from foto{start_from}.png")

    root = tk.Tk()
    root.withdraw()
    input_image_path = filedialog.askopenfilename(
        title="Select input image",
        filetypes=[("Images", "*.png *.jpg *.jpeg")],
    )
    root.destroy()

    if not input_image_path:
        print("No image selected.")
        return

    raw_image = cv2.imread(input_image_path)
    if raw_image is None:
        raise FileNotFoundError(f"Failed to read image: {input_image_path}")

    settings.input_seg_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(settings.input_seg_dir / f"foto{start_from}.png"), raw_image)

    image_bgr, output_image_bgr = load_image_pair(start_from)
    settings.train_input_dir.mkdir(parents=True, exist_ok=True)
    settings.train_output_dir.mkdir(parents=True, exist_ok=True)

    save_index = get_next_save_index(settings.train_input_dir)
    image_bgr = resize_image(image_bgr)
    output_image_bgr = resize_image(output_image_bgr)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    predictor = load_sam()
    predictor.set_image(image_rgb)

    masks_stack: list[np.ndarray] = []
    shape = image_bgr.shape[:2]
    mask_total = np.zeros(shape, dtype=np.uint8)

    def rebuild() -> None:
        nonlocal mask_total
        mask_total = combine_masks(masks_stack, shape)

    def on_click(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        best_mask = masks[int(np.argmax(scores))].astype(np.uint8) * 255
        masks_stack.append(clean_mask(best_mask, kernel_size=5))
        rebuild()
        cv2.imshow("Mask", mask_total)
        print("Mask added")

    cv2.imshow("Image", image_bgr)
    cv2.setMouseCallback("Image", on_click)
    print("Controls: Left-click=add mask | Z=undo | S=save pair | ESC=exit")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("z"):
            if masks_stack:
                masks_stack.pop()
                rebuild()
                cv2.imshow("Mask", mask_total)
                print("Last mask removed")
        elif key == ord("s"):
            name = f"imagen_{save_index}"
            segmented = cv2.bitwise_and(image_bgr, image_bgr, mask=mask_total)
            cv2.imwrite(str(settings.train_input_dir / f"{name}.png"), segmented)
            cv2.imwrite(str(settings.train_output_dir / f"{name}.png"), output_image_bgr)
            print(f"Saved pair: {name}.png")
            save_index += 1
            save_last_index(start_from)
        elif key == 27:
            save_last_index(start_from)
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
