# retico-yolo
A Retico module for ultralytics' [YOLO object detection models](https://docs.ultralytics.com/tasks/detect).  

---

## Installation and Requirements

To use the YOLO module you first need to install the retico-yolo package:
* Install retico-yolo:
```pip install retico-yolo```

  or, for the latest development version from GitHub:
```pip install git+https://github.com/retico-team/retico-yolo.git```

The model weights are downloaded by Ultralytics the first time a model is used.

---

## Modules

### `ObjectDetectionModule`
Subscribes to `ImageIU` and outputs `DetectedObjectsIU` with the bounding boxes of the detected objects. No IU is sent for images where nothing is detected.

**Model versions:** `8`, `10`, `11`, `12`

**Model sizes:** `'n'`, `'s'`, `'m'`, `'l'`, `'x'`

#### Arguments:
* `model_version` (int): the YOLO version to use; defaults to `11`
* `model_size` (str): the size of the model; defaults to `'n'`
* `thresh` (float): the confidence threshold for a detection, between `0` and `1`; defaults to `0.5`
* `model_name` (str): the exact Ultralytics model to load, which overrides `model_version` and `model_size`; defaults to `None`

---

## Example
**Note:** The example uses `WebcamModule` from [retico-vision](https://github.com/retico-team/retico-vision) and `DebugModule` from `retico_core`.

```python
from retico_core.debug import DebugModule
from retico_vision.vision import WebcamModule
from retico_yolo import ObjectDetectionModule

webcam = WebcamModule()
yolo = ObjectDetectionModule(model_version=11, model_size='n')
debug = DebugModule(print_payload_only=True)

webcam.subscribe(yolo)
yolo.subscribe(debug)

webcam.run()
yolo.run()
debug.run()

input()

webcam.stop()
yolo.stop()
debug.stop()
```

---

## Citation
This module uses the Ultralytics YOLO family of object detection models, under
the [GNU AFFERO GENERAL PUBLIC LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).  

More information about Ultralytics and their models can be found in their
[GitHub repository](https://github.com/ultralytics/ultralytics)
and on their [website](https://docs.ultralytics.com/models/).  

---
