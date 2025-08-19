# retico-yolo
A Retico module for ultralytics' [YOLO object detection models](https://docs.ultralytics.com/tasks/detect).  

---

## Requirements and Installation
This module relies on [retico-core](https://github.com/retico-team/retico-core) and 
[retico-vision](https://github.com/retico-team/retico-vision).

Required packages:
- ultralytics

Optionally, install the retico-yolo package using:  
`pip install git+https://github.com/retico-team/retico-yolo.git`

---

## Example
```python
import sys, os

prefix = '<path-to-retico-module-repositories>'

os.environ['RETICO'] = prefix + "retico-core"
os.environ['RETICOV'] = prefix + "retico-vision"
os.environ['YOLO'] = prefix + "retico-yolo"

sys.path.append(os.environ['RETICO'])
sys.path.append(os.environ['RETICOV'])
sys.path.append(os.environ['YOLO'])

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
