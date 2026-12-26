"""Local model execution. Avoid idle spin on the MacBook and keep inference serial."""
from pathlib import Path
import logging
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(1)

def session(path: Path, threads: int=2, providers=None):
    # Small image batches are cheap on the Neural Engine. Keep the original
    # CPU weights available for every head and for cross-backend tests.
    if sys.platform=='darwin' and providers is None and not os.getenv('SKY_CPU'):
        from .coreml import Classifier
        native=path.with_suffix('.mlpackage')
        if path.stem in Classifier.batches and native.exists():
            try:return Classifier(native)
            except (OSError,RuntimeError,AttributeError) as error:
                logging.warning('Using the CPU for %s: %s',path.stem,error)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=threads
    opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.add_session_config_entry("session.inter_op.allow_spinning","0")
    opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path),sess_options=opt,providers=providers or ["CPUExecutionProvider"])

def softmax(x:np.ndarray):
    exp=np.exp(x-x.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)
