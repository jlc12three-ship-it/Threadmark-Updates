"""Research only. Convert existing verified signed graphs without distribution."""
from pathlib import Path
import sys,shutil,gc
from u8_recode import model_dir,convert
app=Path(sys.argv[1]).resolve()
model_dir(app/"models/ultra-draft-lab",app/"models/ultra-draft-u8")
gc.collect()
root=app/"models/ultra121";src=root/"ultra-int8";dst=root/"ultra-u8"
dst.mkdir(exist_ok=True)
stats=convert(src/"encoder-model.onnx",dst/"encoder-model.onnx")
assert stats["convertedMatMulInteger"]>0
for name in ("decoder_joint-model.onnx","vocab.txt"):shutil.copyfile(src/name,dst/name)
