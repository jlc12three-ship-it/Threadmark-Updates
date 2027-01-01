"""Validate that cancelling the actual worker terminates a native descendant."""
from pathlib import Path
import ctypes as c,os,subprocess,sys
from ctypes import wintypes as w
if os.name!='nt':raise SystemExit('Windows cancellation test requires Windows')
script='''import subprocess,sys,time
from preview_job import bind
bind()
p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(600)"],creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
print(p.pid,flush=True)
time.sleep(600)
'''
k=c.WinDLL('kernel32',use_last_error=True);k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];k.OpenProcess.restype=w.HANDLE
k.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];k.WaitForSingleObject.restype=w.DWORD;k.CloseHandle.argtypes=[w.HANDLE]
with subprocess.Popen([sys.executable,'-B','-u','-c',script],cwd=Path(__file__).parent,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as p:
    line=p.stdout.readline();assert line.strip().isdigit(),'Windows job binding failed'
    handle=k.OpenProcess(0x00100000,False,int(line))  # SYNCHRONIZE
    assert handle
    try:
        p.terminate();p.wait(10)
        assert k.WaitForSingleObject(handle,10000)==0,'Cancelled worker left a descendant alive'
    finally:k.CloseHandle(handle)
print('PASS Windows worker cancellation ends native descendants',flush=True)
