import time
import warnings
import threading
from collections import deque
from ultralytics import YOLO
from retico_core.abstract import AbstractModule, UpdateMessage, UpdateType
from retico_vision.vision import ImageIU, DetectedObjectsIU


class ObjectDetectionModule(AbstractModule):

    ULTRALYTICS_UPSTREAM = "https://docs.ultralytics.com/tasks/detect/"
    MODEL_VER_OPTS = {8: 'v8', 10: 'v10', 11: '11', 12: '12'}
    MODEL_SIZE_OPTS = ['n', 's', 'm', 'l', 'x']
    DEFAULT_MODEL_VERSION = 11
    DEFAULT_MODEL_SIZE = 'n'
    DEFAULT_MODEL_THRESHOLD = 0.5

    @staticmethod
    def name():
        return "YOLO Object Detection Module"
    
    @staticmethod
    def description():
        return "An object detection module using YOLO."
    
    @staticmethod
    def input_ius():
        return [ImageIU]

    @staticmethod
    def output_iu():
        return DetectedObjectsIU

    def __init__(self, model_version: int = DEFAULT_MODEL_VERSION, model_size: str = DEFAULT_MODEL_SIZE,
                 thresh: float = DEFAULT_MODEL_THRESHOLD, model_name: str = None, **kwargs):
        """
        Initializes a YOLO Object Detection Module.

        Usage example for yolo11n.pt:

        yolo = ObjectDetectionModule(model_version=11, model_size='n', thresh=0.5)

        Args:
            model_version (int): The model version number to use.
            model_size (str): The size to be used for the specified model.
            thresh (float): The threshold value to use for detections.
            model_name (str): An optional parameter for specifying the exact model to use.
        """
        super().__init__(**kwargs)
        
        self.model_name = model_name


        if self.model_name is not None:  # Ignore provided model options and use model_name directly. !!Experimental!!
            self.model_version = None
            self.model_size = None

            try:  # try to initialize YOLO model using given model_name
                print(f"WARNING -- Initializing YOLO model with model_name: '{self.model_name}'. "
                      "Only set model_name if you know what you're doing.")
                self.model = YOLO(self.model_name)
            except FileNotFoundError:  # set default model name because given model_name failed
                self.model_version = self.MODEL_VER_OPTS[self.DEFAULT_MODEL_VERSION]
                self.model_size = self.DEFAULT_MODEL_SIZE
                warnings.warn(f"Failed to get yolo model '{self.model_name}'. "
                              "Only use model_name if you know what you're doing. "
                              f"Defaulting to 'yolo{self.model_version}{self.model_size}.pt'. "
                              f"See {self.ULTRALYTICS_UPSTREAM} for more info.")
                self.model_name = f'yolo{self.model_version}{self.model_size}.pt'
        else:  # Initialize YOLO model using provided model options.
            self.model_version = model_version
            self.model_size = model_size

            if self.model_version not in self.MODEL_VER_OPTS.keys():
                self.model_version = self.MODEL_VER_OPTS[self.DEFAULT_MODEL_VERSION]
                warnings.warn(f"Model version not in version options. Version options: {self.MODEL_VER_OPTS.keys()} "
                              f"Version defaulting to '{self.model_version}'. "
                              f"See {self.ULTRALYTICS_UPSTREAM} for more info.")
            else:
                self.model_version = self.MODEL_VER_OPTS[self.model_version]

            if self.model_size not in self.MODEL_SIZE_OPTS:
                self.model_size = self.DEFAULT_MODEL_SIZE
                warnings.warn(f"Model size not in size options. Size options: {self.MODEL_SIZE_OPTS} "
                              f"Size defaulting to '{self.model_size}'. See {self.ULTRALYTICS_UPSTREAM} for more info.")

            self.model_name = f'yolo{self.model_version}{self.model_size}.pt'

        if thresh < 0 or thresh > 1:
            self.thresh = self.DEFAULT_MODEL_THRESHOLD
            warnings.warn(f"Invalid threshold value. Valid range: [0.0, 1.0] Defaulting to '{self.thresh}'.")
        else:
            self.thresh = thresh

        self.model = YOLO(f'{self.model_name}')
        self.queue = deque(maxlen=1)
        self._detector_thread_active = False

    def process_update(self, update_message):
        for iu, ut in update_message:
            if ut == UpdateType.ADD:
                self.queue.append(iu)
    
    def _detector_thread(self):
        """Inference loop for getting detections and producing update messages."""
        while self._detector_thread_active:
            if len(self.queue) == 0:
                time.sleep(0.5)
                continue

            input_iu = self.queue.popleft()
            image = input_iu.payload  # assume PIL image

            results = self.model.predict(image, save=False, verbose=False, conf=self.thresh)

            # for single image, batch size is 1
            valid_boxes = results[0].boxes.xyxy.cpu().numpy()
            # valid_score = results[0].boxes.conf.cpu().numpy()
            # valid_cls = results[0].boxes.cls.cpu().numpy()
            # print(valid_boxes)

            if len(valid_boxes) == 0: continue  # if nothing detected return
            
            output_iu = self.create_iu(input_iu)
            output_iu.set_detected_objects(image, valid_boxes, "bb")
            um = UpdateMessage.from_iu(output_iu, UpdateType.ADD)
            self.append(um)

    def prepare_run(self):
        self._detector_thread_active = True
        threading.Thread(target=self._detector_thread).start()
    
    def shutdown(self):
        self._detector_thread_active = False
