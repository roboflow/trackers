---
description: Python API reference for I/O utilities in Roboflow Trackers — video frame reading, MOT-format file loading, and webcam/RTSP stream support.
---

# I/O API

::: trackers.io.video.frames_from_source

## MOT files

`load_mot_file` returns a dictionary from frame number (1-based, as in the file) to the rows of that frame. Each value has the NumPy arrays `ids`, `boxes` (`left, top, width, height`), `confidences` and `classes`. There is no public function that writes MOT files; `trackers track --output.mot_results` writes them.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from trackers import load_mot_file

tmp = TemporaryDirectory()  # keeps the example away from your own files
path = Path(tmp.name, "example.txt")
path.write_text("1,1,100,200,50,80,1,-1,-1,-1\n2,1,105,198,50,80,1,-1,-1,-1\n")

frames = load_mot_file(path)
print(sorted(frames))  # [1, 2]
print(frames[2].ids, frames[2].boxes)  # [1] [[105. 198.  50.  80.]]
```

::: trackers.io.mot.load_mot_file
