"""Research-only reduced-range constant signed MatMul weights.

For symmetric zero-point int8 weights q in [-128,127], replace q with
round(q/2), scale with 2*scale. This is LOSSY, not the exact unsigned
re-encoding. |q_new| <= 64 avoids the AVX2 U8S8 adjacent-pair i16 overflow:
2*255*64 = 32640. All graph uses of a modified initializer must be accounted
for through the actual dequantization structure. Abort on unknown topology.
"""
from pathlib import Path
from collections import defaultdict,Counter
import sys,shutil,tempfile,time,json,gc
import numpy as np
import onnx
from onnx import numpy_helper,TensorProto,helper
def index(graph):
    uses=defaultdict(set);producer={}
    for i,node in enumerate(graph.node):
        for x in node.input:
            if x:uses[x].add(i)
        for x in node.output:
            if x:producer[x]=i
    return uses,producer
def no_nested(graph):
    # This model path is intended only for flat inference graphs. A nested
    # graph could reference an outer initializer invisibly to the use index.
    for node in graph.node:
        for at in node.attribute:
            if at.type in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS):
                raise ValueError("nested graph: cannot prove initializer uses")
def convert(source,dest):
    tick=time.monotonic()
    model=onnx.load_model(str(source),load_external_data=True)
    g=model.graph;no_nested(g);uses,producer=index(g)
    init={t.name:t for t in g.initializer}
    iface={v.name for v in g.input}|{v.name for v in g.output}
    expected=defaultdict(set);kind={};stats=Counter()
    def claim(name,typ,node):
        if name not in init or name in iface:raise ValueError("initializer is not an exclusive constant")
        if name in kind and kind[name]!=typ:raise ValueError("initializer type conflict")
        kind[name]=typ;expected[name].add(node)
    def dynamic_scale(qname):
        if qname not in producer:return None
        n=g.node[producer[qname]]
        if n.op_type=="DynamicQuantizeLinear" and n.output[0]==qname:return n.output[1]
        return None
    for i,n in enumerate(g.node):
        if n.op_type not in ("MatMulInteger","QLinearMatMul"):continue
        widx,zidx=(1,3) if n.op_type=="MatMulInteger" else (3,5)
        if len(n.input)<=widx:raise ValueError("malformed quantized matrix op")
        name=n.input[widx]
        if name not in init:
            stats["dynamicWeight"]+=1;continue
        weight=init[name]
        if weight.data_type!=TensorProto.INT8:
            stats["unsignedOrOtherWeight"]+=1;continue
        if len(n.input)>zidx and n.input[zidx]:
            zp=init.get(n.input[zidx])
            if zp is None or zp.data_type!=TensorProto.INT8 or np.any(numpy_helper.to_array(zp)):
                raise ValueError("nonzero/dynamic signed weight zero point")
        claim(name,"weight",i)
        if n.op_type=="QLinearMatMul":
            scale=n.input[4];claim(scale,"scale",i)
        else:
            # ORT dynamic quantize: MatMulInteger -> Cast -> Mul(cast,
            # Mul(activation_scale, constant_weight_scale)). Validate each edge,
            # not an initializer-name heuristic.
            consumers=uses[n.output[0]]
            if len(consumers)!=1:raise ValueError("ambiguous MatMulInteger consumers")
            cidx=next(iter(consumers));cast=g.node[cidx]
            if cast.op_type!="Cast":raise ValueError("integer output not Cast")
            cs=uses[cast.output[0]]
            if len(cs)!=1:raise ValueError("ambiguous integer cast consumers")
            mi=next(iter(cs));m=g.node[mi]
            if m.op_type!="Mul" or len(m.input)!=2:raise ValueError("missing output dequantization Mul")
            combined=next((x for x in m.input if x!=cast.output[0]),None)
            if combined not in producer:raise ValueError("missing combined scale producer")
            si=producer[combined];sc=g.node[si]
            if sc.op_type!="Mul" or len(sc.input)!=2:raise ValueError("missing dynamic scale Mul")
            act=dynamic_scale(n.input[0])
            if act is None or act not in sc.input:raise ValueError("activation scale topology unknown")
            scale=next(x for x in sc.input if x!=act)
            claim(scale,"scale",si)
            if uses[combined]!={mi}:raise ValueError("combined scale has extra users")
        if init[scale].data_type not in (TensorProto.FLOAT,TensorProto.FLOAT16):
            raise ValueError("unexpected weight scale dtype")
        stats["converted"+n.op_type]+=1
    if not stats["convertedMatMulInteger"] and not stats["convertedQLinearMatMul"]:
        # Graph may be an unquantized decoder. Preserve it bit-for-bit only if
        # it has no signed constant integer MatMul uses at all.
        return dict(stats)
    for name in kind:
        if uses[name]!=expected[name]:
            raise ValueError("unaccounted initializer consumer: "+name)
    for name,typ in kind.items():
        t=init[name];v=numpy_helper.to_array(t)
        if typ=="weight":
            if v.dtype!=np.int8:raise ValueError("unexpected signed weight dtype")
            out=np.rint(v.astype(np.float32)*.5).astype(np.int8)
            assert np.min(out)>=-64 and np.max(out)<=64
            assert np.max(np.abs(out.astype(np.int16)*2-v.astype(np.int16)))<=1
            stats["weightTensors"]+=1;stats["weightValues"]+=v.size
        else:
            if not np.all(np.isfinite(v)) or not np.all(v>0):raise ValueError("invalid weight scales")
            out=v*2
            if not np.all(np.isfinite(out)):raise ValueError("scale overflow")
            stats["scaleTensors"]+=1
        t.CopyFrom(numpy_helper.from_array(out,name))
    onnx.save_model(model,str(dest),save_as_external_data=True,all_tensors_to_one_file=True,
                    location=dest.name+".data",size_threshold=1024)
    del model;gc.collect();onnx.checker.check_model(str(dest))
    print("RANGE7_GRAPH",source.name,json.dumps(dict(stats)),round(time.monotonic()-tick,3),flush=True)
    return dict(stats)
def check_range(path):
    # Verify reduced-range constant matrix weights after native FP32 quantize.
    from onnx import TensorProto,numpy_helper
    model=onnx.load_model(str(path),load_external_data=True)
    init={t.name:t for t in model.graph.initializer};n=0
    for q in model.graph.node:
        if q.op_type not in ("MatMulInteger","QLinearMatMul"):continue
        idx=1 if q.op_type=="MatMulInteger" else 3
        t=init.get(q.input[idx])
        if t is not None and t.data_type==TensorProto.INT8:
            a=numpy_helper.to_array(t);assert int(a.min())>=-64 and int(a.max())<=64,(t.name,int(a.min()),int(a.max()))
            n+=1
    if not n:raise ValueError("no reduced-range weight evidence")
    print("RANGE7_CHECKED",path.name,n,flush=True)
def test():
    from onnxruntime.quantization import quantize_dynamic,QuantType
    import onnxruntime as ort
    a=np.array([-128,-127,-126,-3,-1,0,1,3,126,127],np.int8)
    b=np.rint(a.astype(np.float32)*.5).astype(np.int8)
    assert np.max(np.abs(a.astype(np.int16)-b.astype(np.int16)*2))<=1
    assert np.max(np.abs(b.astype(np.int16)))*255*2<=32767
    with tempfile.TemporaryDirectory() as d:
        p=Path(d);x=helper.make_tensor_value_info("x",TensorProto.FLOAT,[None,4]);y=helper.make_tensor_value_info("y",TensorProto.FLOAT,[None,2])
        w=np.array([[1.,-2.],[.2,.9],[-.8,1.5],[2.4,-.2]],np.float32)
        model=helper.make_model(helper.make_graph([helper.make_node("MatMul",["x","w"],["y"])],"test",[x],[y],[numpy_helper.from_array(w,"w")]),opset_imports=[helper.make_opsetid("",17)],ir_version=10)
        onnx.save(model,str(p/"float.onnx"))
        quantize_dynamic(str(p/"float.onnx"),str(p/"int.onnx"),weight_type=QuantType.QInt8,per_channel=True)
        stats=convert(p/"int.onnx",p/"range.onnx");assert stats["convertedMatMulInteger"]==1
        check_range(p/"range.onnx")
        values=np.array([[.5,-.7,.4,.9],[1.,1.,1.,1.]],np.float32)
        out=ort.InferenceSession(str(p/"range.onnx"),providers=["CPUExecutionProvider"]).run(None,{"x":values})[0]
        assert np.allclose(out,values@w,atol=.1)
    print("RANGE7_TESTS_PASS",flush=True)
def prepare(app):
    # Download verified existing draft and conditioned source via previous
    # pinned preparation code. No additional model distribution.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"engine121"))
    from quantize_ultra import prepare as prepare_source,quantize
    from draft_assets import models
    from onnxruntime.quantization import quantize_dynamic,QuantType
    root=app/"models"/"ultra121";source=prepare_source(root)
    full=root/"ultra-int8";quantize(source,full)
    draft=models(app/"models"/"ultra-draft-lab")
    dest=app/"models"/"ultra-draft-range7";dest.mkdir(exist_ok=True)
    for name in ("encoder-model.int8.onnx","decoder_joint-model.int8.onnx"):
        dst=dest/name;stats=convert(draft/name,dst)
        if not stats.get("convertedMatMulInteger",0) and not stats.get("convertedQLinearMatMul",0):
            # No signed constant integer MatMul: copy graph. Draft model
            # downloads are self-contained; assert no external tensors.
            g=onnx.load_model(str(draft/name),load_external_data=False)
            assert all(t.data_location!=TensorProto.EXTERNAL for t in g.graph.initializer)
            shutil.copyfile(draft/name,dst)
        else:check_range(dst)
    shutil.copyfile(draft/"vocab.txt",dest/"vocab.txt")
    assert (dest/"encoder-model.int8.onnx").exists()
    out=root/"ultra-range7";out.mkdir(exist_ok=True)
    tick=time.monotonic()
    quantize_dynamic(str(source/"encoder-model.onnx"),str(out/"encoder-model.onnx"),
        op_types_to_quantize=["MatMul"],weight_type=QuantType.QInt8,
        per_channel=True,reduce_range=True,use_external_data_format=True,
        extra_options={"MatMulConstBOnly":True})
    print("RANGE7_QUANT_SECONDS",round(time.monotonic()-tick,3),flush=True)
    check_range(out/"encoder-model.onnx")
    for name in ("decoder_joint-model.onnx","vocab.txt"):shutil.copyfile(source/name,out/name)
if __name__=="__main__":
    if len(sys.argv)==1:test()
    else:prepare(Path(sys.argv[1]).resolve())
