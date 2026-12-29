"""CPU guardrails and exact-input reuse. No tests write to a user's workspace."""
import os, sys, types
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path.cwd()/'engine'))
import numpy as np
import inference as inf

class Toy:
    def __init__(self, device="cpu"):
        self.model = types.SimpleNamespace(device=device)
        self.calls = 0
    def encode(self, x):
        self.calls += 1
        return object()

env=dict(THREADMARK_CPU_MODE="balanced",THREADMARK_DETAIL="efficient")
key="CT2_CPU_ALLOCATOR_CACHE_MB"
with patch.dict(os.environ,env,clear=True), patch.object(inf,'_available_bytes',return_value=8*1024**3) as available:
    for name in ['small', 'base.en', None, 'large-v3']:
        inf.configure_turbo(name)
        assert key not in os.environ
        assert inf.decoder_type(Toy,name) is Toy
    for avail in [0, 1*1024**3]:
        available.return_value=avail
        inf.configure_turbo("turbo")
        assert key not in os.environ
        assert inf.decoder_type(Toy,"turbo") is Toy
    available.return_value=8*1024**3
    with patch.dict(os.environ, THREADMARK_CPU_MODE='quiet'):
        inf.configure_turbo('turbo')
        assert key not in os.environ and inf.decoder_type(Toy,'turbo') is Toy
    with patch.dict(os.environ, THREADMARK_DETAIL='thorough'):
        assert inf.decoder_type(Toy,'turbo') is Toy
    with patch.dict(os.environ, CT2_CPU_ALLOCATOR_CACHE_MB='0'):
        inf.configure_turbo('turbo')
        assert os.environ[key]=='0'
    inf.configure_turbo('turbo')
    assert os.environ[key]=='384'
    print("PASS memory budget, no changes to Quiet or other models, explicit allocator override")
    for name in ['turbo','turbo-int8']:
        cls=inf.decoder_type(Toy,name)
        model=cls()
        clip=np.ones((1,128,3000),dtype=np.float32)
        encoded=model.encode(clip)
        other=cls()
        assert other.encode(clip[0]) is not encoded
        assert model.encode(clip[0]) is encoded and model.calls==1 and model.reused_encodes==1
        assert model.encode(clip[0]) is not encoded and model.calls==2
        first=model.encode(clip)
        clip[0,-1,-1]=np.nextafter(np.float32(1),np.float32(2))
        assert model.encode(clip[0]) is not first
        original=model.encode(clip)
        assert model.encode(clip[0].astype('f8')) is not original
        original=model.encode(clip)
        assert model.encode(clip[0,:,:-1]) is not original
        assert model.encode(clip[0]) is not original
        different=np.full_like(clip,3)
        first=model.encode(clip)
        second=model.encode(different)
        assert model.encode(different[0]) is second and first is not second
        assert model.reused_encodes==2
        gpu=cls('cuda')
        assert gpu.encode(clip) is not gpu.encode(clip[0]) and gpu._single_clip is None
        assert gpu.reused_encodes==0
    print("PASS Turbo and Compact exact reuse, per-instance isolation, single-use, one-sample mismatch, shape/dtype, CUDA passthrough")
