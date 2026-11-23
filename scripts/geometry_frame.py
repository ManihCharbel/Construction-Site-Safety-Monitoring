"""Select ground references or zone vertices on a local frame."""

from pathlib import Path

import cv2


def read_frame(source: Path, index: int):
    if index < 0:
        raise ValueError("frame index must be nonnegative")
    if index == 0 and (image := cv2.imread(str(source))) is not None:
        return image
    capture = cv2.VideoCapture(str(source))
    try:
        if index and not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f"cannot seek to frame {index}")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"cannot read frame {index} from {source}")
        return frame
    finally:
        capture.release()


def click_points(frame, minimum: int, title: str) -> list[list[float]]:
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title(title)
    height, width = frame.shape[:2]
    scale = min(
        1, (root.winfo_screenwidth() * 0.85) / width, (root.winfo_screenheight() * 0.75) / height
    )
    shown = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    image = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes(), format="PPM")
    canvas = tk.Canvas(root, width=w, height=h, highlightthickness=0)
    canvas.pack()
    selected: list[tuple[int, int]] = []
    accepted = False

    def redraw():
        canvas.delete("all")
        canvas.create_image(0, 0, image=image, anchor="nw")
        for index, (x, y) in enumerate(selected, 1):
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="yellow")
            canvas.create_text(x + 12, y, text=str(index), fill="yellow")
        if minimum == 3 and len(selected) >= 2:
            canvas.create_line(
                *(coordinate for point in selected for coordinate in point), fill="yellow", width=2
            )
        if minimum == 3 and len(selected) >= 3:
            canvas.create_line(*selected[-1], *selected[0], fill="yellow", dash=(4, 4))

    def click(event):
        selected.append((event.x, event.y))
        redraw()

    def undo():
        if selected:
            selected.pop()
            redraw()

    def finish():
        nonlocal accepted
        if len(selected) < minimum:
            messagebox.showerror(title, f"Select at least {minimum} points.", parent=root)
            return
        accepted = True
        root.destroy()

    canvas.bind("<Button-1>", click)
    tk.Button(root, text="Undo point", command=undo).pack(side="left")
    tk.Button(root, text="Use selected points", command=finish).pack(side="right")
    redraw()
    root.mainloop()
    if not accepted:
        raise SystemExit("Selection cancelled")
    return [[x * width / w, y * height / h] for x, y in selected]
