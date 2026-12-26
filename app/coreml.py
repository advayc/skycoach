"""Optional native accelerator. The only device API here is local inference."""
import ctypes as c
import hashlib
import json
import os,sys
from pathlib import Path

import numpy as np

from . import ROOT

class CompiledModel:
    def __init__(self, path: Path):
        lib = c.CDLL(str(ROOT / '.cache/bin/libsky.dylib'))
        strings = [c.c_char_p]*3
        lib.sky_load.argtypes = strings
        lib.sky_load.restype = c.c_void_p
        lib.sky_predict.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int,
                                    c.c_void_p, c.c_int, c.c_char_p]
        lib.sky_predict.restype = c.c_int
        lib.sky_free.argtypes = [c.c_void_p]
        lib.sky_free.restype = None
        self.lib = lib
        err = c.create_string_buffer(512)
        bundle = hashlib.sha256()
        for f in sorted(path.rglob('*')):
            if f.is_file(): bundle.update(f.read_bytes())
        cache = (Path.home()/'Library/Caches/ca.advay.skycoach/coreml') if getattr(sys,'frozen',False) else ROOT/'.cache/coreml'
        cache.mkdir(parents=True, exist_ok=True)
        name = str(bundle.hexdigest()[:16]) + '.mlmodelc'
        self.model = lib.sky_load(os.fsencode(path),os.fsencode(cache/name),err)
        if not self.model:
            raise RuntimeError(err.value.decode())
    def close(self):
        if getattr(self, 'model', None):
            self.lib.sky_free(self.model)
            self.model=None
    def __del__(self):
        self.close()

class NativeDetector(CompiledModel):
    def __call__(self, blob):
        assert blob.flags.c_contiguous and blob.dtype == np.float32 and blob.shape[:2]==(1,3)
        h,w = blob.shape[2:]
        n=sum((h//s)*(w//s) for s in [8,16,32])
        out=np.empty((6,n), dtype=np.float32)
        err=c.create_string_buffer(512)
        if self.lib.sky_predict(self.model,blob.ctypes.data,h,w,out.ctypes.data,n,err):
            raise RuntimeError(err.value.decode())
        return out

class Classifier(CompiledModel):
    """An ONNX-compatible front end for the optional fixed-batch Core ML heads."""
    batches={'team':12,'hand':9,'bodies':6,'vitals':12}
    def __init__(self,path):
        super().__init__(path)
        self.lib.sky_scores.argtypes=[c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_void_p,c.c_int,c.c_char_p]
        self.lib.sky_scores.restype=c.c_int
        self.batch=self.batches[path.stem]
        self.width=(len(json.loads(path.with_suffix('.json').read_text())) if path.stem in ('bodies','hand') else 2)
    def run(self,outputs,inputs):
        blob=inputs['bgr']
        if blob.ndim!=4 or blob.shape[1]!=3:raise ValueError('Expected an NCHW input.')
        size,_,h,w=blob.shape
        n=self.batch
        out=np.empty((((size+n-1)//n)*n,self.width),np.float32)
        err=c.create_string_buffer(512)
        for i in range(0,size,n):
            batch=blob[i:i+n]
            if len(batch)==n:
                block=np.ascontiguousarray(batch,dtype='float32')
            else:
                block=np.zeros((n,3,h,w),np.float32)
                block[:len(batch)]=batch
            if self.lib.sky_scores(self.model,block.ctypes.data,n,h,w,out[i:].ctypes.data,self.width,err):
                raise RuntimeError(err.value.decode())
        return [out[:size]]
