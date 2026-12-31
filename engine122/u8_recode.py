"""Exact signed-to-unsigned re-encoding of constant ONNX weights.

For MatMulInteger (and QLinearMatMul), q_u=q_s+128, zp_u=zp_s+128.
This preserves every dequantized weight and its scale, but selects the
unsigned kernel which avoids U8S8 intermediate saturation on older x86.
No training, no model distribution, no changed tokenizer.
"""
from pathlib import Path
from collections import Counter
import sys,shutil,json,hashlib,time
import numpy as np
import onnx
from onnx import numpy_helper,TensorProto
def convert(source,dest):
    start=time.monotonic()
    model=onnx.load_model(str(source),load_external_data=True);invented=set();stats=Counter()
    g=model.graph
    original={t.name:t for t in g.initializer}
    names=set(original)|{v.name for v in g.input}|{v.name for v in g.output}|{x for n in g.node for x in n.output}
    cache={};old=set()
    def new(tensor,label):
        name=tensor.name
        if name in cache:return cache[name]
        value=numpy_helper.to_array(tensor)
        assert value.dtype==np.int8
        dst=(value.astype(np.int16)+128).astype(np.uint8)
        assert np.array_equal(dst.astype(np.int16)-128,value)
        fresh=name+"__threadmark_u8"
        if fresh in names:raise ValueError("name collision")
        names.add(fresh);g.initializer.append(numpy_helper.from_array(dst,fresh));cache[name]=fresh;old.add(name)
        stats["converted"+label]+=1
        return fresh
    scalar="__threadmark_unsigned_zero"
    for n in g.node:
        if n.op_type=="MatMulInteger":widx,zidx=1,3
        elif n.op_type=="QLinearMatMul":widx,zidx=3,5
        else:continue
        if len(n.input)<=widx:raise ValueError("invalid operator")
        tensor=original.get(n.input[widx])
        if tensor is None:stats["dynamicWeight"]+=1;continue
        if tensor.data_type!=TensorProto.INT8:stats["nonSignedWeight"]+=1;continue
        zname=n.input[zidx] if len(n.input)>zidx else ""
        if zname and (zname not in original or original[zname].data_type!=TensorProto.INT8):
            stats["dynamicOrNonSignedZeroPoint"]+=1;continue
        n.input[widx]=new(tensor,"Weight")
        if zname:zfresh=new(original[zname],"ZeroPoint")
        else:
            if scalar not in names:
                names.add(scalar);g.initializer.append(numpy_helper.from_array(np.array(128,dtype=np.uint8),scalar))
            zfresh=scalar
        while len(n.input)<=zidx:n.input.append("")
        n.input[zidx]=zfresh
        stats["converted"+n.op_type]+=1
    # Drop only obsolete initializer names after checking nested graph inputs.
    def used(graph):
        ans={i for n in graph.node for i in n.input if i}|{v.name for v in graph.input}|{v.name for v in graph.output}
        for n in graph.node:
            for at in n.attribute:
                if at.type==onnx.AttributeProto.GRAPH:ans.update(used(at.g))
                elif at.type==onnx.AttributeProto.GRAPHS:
                    for sg in at.graphs:ans.update(used(sg))
        return ans
    live=used(g)
    for i in range(len(g.initializer)-1,-1,-1):
        if g.initializer[i].name in old and g.initializer[i].name not in live:
            del g.initializer[i];stats["retiredInitializers"]+=1
    onnx.save_model(model,str(dest),save_as_external_data=True,all_tensors_to_one_file=True,
                   location=dest.name+".data",size_threshold=1024)
    onnx.checker.check_model(str(dest))
    print("U8_RECODE",source.name,json.dumps(dict(stats)),round(time.monotonic()-start,3),flush=True)
    return stats
def model_dir(source,dest):
    dest.mkdir(exist_ok=True)
    n=0
    for name in ("encoder-model.int8.onnx","decoder_joint-model.int8.onnx"):
        q=convert(source/name,dest/name)
        n+=q["convertedMatMulInteger"]+q["convertedQLinearMatMul"]
    if n==0:raise ValueError("no signed constant MatMul weights to re-encode")
    shutil.copyfile(source/"vocab.txt",dest/"vocab.txt")
    return dest
def test():
    # The stored UINT8 weights and zero points represent exactly the same
    # signed values; even deliberately large dot products must agree in int32.
    a=np.array([[255,255,254,0],[10,30,120,128]],dtype=np.uint8)
    b=np.array([[127,-128],[127,-128],[127,-128],[-90,80]],dtype=np.int8)
    z=np.array([0,-3],dtype=np.int8)
    u=(b.astype(np.int16)+128).astype(np.uint8);uz=(z.astype(np.int16)+128).astype(np.uint8)
    expected=a.astype(np.int32)@(b.astype(np.int32)-z.astype(np.int32))
    assert np.array_equal(expected,a.astype(np.int32)@(u.astype(np.int32)-uz.astype(np.int32)))
    print("PASS exact centered signed/unsigned arithmetic")
if __name__=="__main__":test()
