"""Drive the actual setup window on a disposable Windows Actions machine."""
import ctypes,os,subprocess,time,winreg
from ctypes import wintypes as w
from pathlib import Path
user=ctypes.WinDLL("user32",use_last_error=True)
callback=ctypes.WINFUNCTYPE(w.BOOL,w.HWND,w.LPARAM)
user.EnumWindows.argtypes=(callback,w.LPARAM)
user.EnumChildWindows.argtypes=(w.HWND,callback,w.LPARAM)
user.GetWindowThreadProcessId.argtypes=(w.HWND,ctypes.POINTER(w.DWORD))
user.SendMessageTimeoutW.argtypes=(w.HWND,w.UINT,w.WPARAM,w.LPARAM,w.UINT,w.UINT,ctypes.POINTER(ctypes.c_size_t))
user.PostMessageW.argtypes=(w.HWND,w.UINT,w.WPARAM,w.LPARAM)
user.IsWindowVisible.argtypes=[w.HWND]
def controls(pid):
    found={}
    def visit(hwnd,parent):
        owner=w.DWORD()
        user.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
        if owner.value==pid and user.IsWindowVisible(hwnd):
            buf=ctypes.create_unicode_buffer(300)
            result=ctypes.c_size_t()
            if user.SendMessageTimeoutW(hwnd,13,len(buf),ctypes.addressof(buf),2,1000,ctypes.byref(result)):
                if buf.value:found[buf.value]=(hwnd,parent)
            if not parent:user.EnumChildWindows(hwnd,find,hwnd)
        return True
    find=callback(visit)
    user.EnumWindows(find,0)
    return found
def install(setup,env,action):
    assert os.getenv("GITHUB_ACTIONS")=="true"
    cmd=[setup] if action=="Install" else [setup,"--repair"]
    with subprocess.Popen(cmd,env=env) as proc:
        try:
            pressed=False
            for _ in range(440):
                if proc.poll() is not None:raise RuntimeError("Installer closed early")
                window=controls(proc.pid)
                if action in window and not pressed:
                    user.PostMessageW(window[action][0],0xF5,0,0)
                    pressed=True
                if "Launch Threadmark" in window:
                    user.PostMessageW(window["Launch Threadmark"][1],0x10,0,0)
                    assert proc.wait(timeout=15)==0
                    print("PASS actual Setup.exe window",action,flush=True)
                    return
                if "Could not finish" in window:raise RuntimeError("Installer displayed an error: "+str(list(window)))
                time.sleep(.5)
            raise TimeoutError("Installer UI: "+str(list(window)))
        finally:
            if proc.poll() is None:proc.kill()
