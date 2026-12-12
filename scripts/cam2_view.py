"""Live view of cam2, from .env. Press q to quit. Moves nothing.

python scripts/cam2_view.py

Two requests are kept in flight at once, which gets more frames per second from the cell than asking one at a time.
"""

import sys
import threading

import cv2
import numpy as np

from cell_api import CellError
from forgis_team import CellConfig

CAMERA = "cam2"
WINDOW = f"{CAMERA} (q: quit)"


def main() -> int:
    cell = CellConfig.load().connect()
    latest = None  # the newest JPEG from the cell
    count = 0  # how many different frames have come in
    lock = threading.Lock()
    running = True

    def fetch() -> None:
        nonlocal latest, count
        while running:
            try:
                jpeg = cell.image(CAMERA)
            except CellError as e:  # e.g. "frames not fresh": skip it and ask again
                print(e)
                continue
            with lock:
                if jpeg != latest:  # the cell sometimes answers twice with the same frame
                    latest = jpeg
                    count += 1

    for _ in range(2):
        threading.Thread(target=fetch, daemon=True).start()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # resizable: drag its corner
    cv2.resizeWindow(WINDOW, 800, 600)

    shown = 0
    while True:
        with lock:
            jpeg, n = latest, count
        if jpeg is not None and n != shown:
            cv2.imshow(WINDOW, cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
            shown = n
        if cv2.waitKey(5) & 0xFF == ord("q"):
            break

    running = False
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
