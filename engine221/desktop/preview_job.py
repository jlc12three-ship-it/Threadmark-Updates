"""Contain optional native descendants in a Windows kill-on-close job."""
import os
_JOB=None

def bind():
    global _JOB
    if _JOB is not None:return _JOB
    if os.name!='nt':raise RuntimeError('This preview is qualified for Windows only')
    import ctypes as c
    from ctypes import wintypes as w
    class Basic(c.Structure):
        _fields_=[('PerProcessUserTimeLimit',c.c_int64),('PerJobUserTimeLimit',c.c_int64),
                  ('LimitFlags',w.DWORD),('MinimumWorkingSetSize',c.c_size_t),('MaximumWorkingSetSize',c.c_size_t),
                  ('ActiveProcessLimit',w.DWORD),('Affinity',c.c_size_t),('PriorityClass',w.DWORD),('SchedulingClass',w.DWORD)]
    class IO(c.Structure):
        _fields_=[(n,c.c_uint64) for n in ('ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
    class Extended(c.Structure):
        _fields_=[('BasicLimitInformation',Basic),('IoInfo',IO),('ProcessMemoryLimit',c.c_size_t),('JobMemoryLimit',c.c_size_t),('PeakProcessMemoryUsed',c.c_size_t),('PeakJobMemoryUsed',c.c_size_t)]
    k=c.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.argtypes=[c.c_void_p,w.LPCWSTR];k.CreateJobObjectW.restype=w.HANDLE
    k.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD];k.SetInformationJobObject.restype=w.BOOL
    k.GetCurrentProcess.restype=w.HANDLE
    k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE];k.AssignProcessToJobObject.restype=w.BOOL
    k.CloseHandle.argtypes=[w.HANDLE];k.CloseHandle.restype=w.BOOL
    job=k.CreateJobObjectW(None,None)
    if not job:raise c.WinError(c.get_last_error())
    info=Extended();info.BasicLimitInformation.LimitFlags=0x2000
    if not k.SetInformationJobObject(job,9,c.byref(info),c.sizeof(info)) or not k.AssignProcessToJobObject(job,k.GetCurrentProcess()):
        error=c.get_last_error();k.CloseHandle(job);raise c.WinError(error)
    # Intentionally keep the non-inheritable handle until this recording
    # worker exits. Windows then closes it and kills any surviving child.
    _JOB=job;return job
