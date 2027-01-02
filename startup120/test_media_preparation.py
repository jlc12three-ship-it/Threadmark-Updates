"""Media stall and cancellation tests. No library recordings or network."""
import os, sys, time, tempfile, threading, subprocess, shutil, wave, struct, math
from pathlib import Path
app=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(app))
from workspace import watched_output, playback_command, peak_levels, has_playback, FFMPEG
def child(code):
    return subprocess.Popen([sys.executable,'-u','-c',code],stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
def check_stall(code,advance=None):
    p=child(code)
    now=time.monotonic()
    try:
        with p:
            try:list(watched_output(p,p.stdout.readline,advance=advance,timeout=.6))
            except ValueError as e:assert "stopped making progress" in str(e)
            else:raise AssertionError("Stalled child not detected")
        assert p.poll() is not None and time.monotonic()-now<4
    finally:
        if p.poll() is None:p.kill();p.wait()
check_stall("import time;time.sleep(30)")
check_stall("import time\nfor _ in range(100):print('same');time.sleep(.1)",lambda _:False)
print("PASS silent and repeating-heartbeat media hangs are stopped",flush=True)
p=child("import time;time.sleep(30)")
cancel=threading.Event();timer=threading.Timer(.2,cancel.set);timer.start()
try:
    with p:
        try:list(watched_output(p,p.stdout.readline,cancel.is_set,timeout=90))
        except InterruptedError:pass
        else:raise AssertionError("Cancellation not honoured")
    assert p.poll() is not None
finally:timer.cancel()
print("PASS cancellation of blocked audio output pipe",flush=True)
p=child("print('ok')")
with p:assert [line.rstrip(b'\r\n') for line in watched_output(p,p.stdout.readline)]==[b'ok'] and p.returncode==0
print("PASS normal worker exit",flush=True)
if shutil.which(FFMPEG) or Path(FFMPEG).is_file():
    with tempfile.TemporaryDirectory() as td:
        source=Path(td)/"source.wav";playback=Path(td)/"playback.mp3"
        with wave.open(str(source),"wb") as f:
            f.setparams((1,2,16000,0,'NONE','not compressed'))
            f.writeframes(b''.join(struct.pack('<h',int(5000*math.sin(i*.1))) for i in range(32000)))
        before=source.read_bytes()
        with subprocess.Popen(playback_command(source,playback,False),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as p:
            out=b''.join(watched_output(p,p.stdout.readline))
            assert p.returncode==0 and b'out_time_us=' in out and has_playback(playback)
        peaks=peak_levels(playback)
        assert 1.9<peaks['duration']<2.2 and peaks['peaks'] and source.read_bytes()==before
    print("PASS actual FFmpeg progress, waveform, and byte-preserved source",flush=True)
else:print("SKIP real FFmpeg: not present on this local test host",flush=True)
# An already-imported source survives process stop/restart and remains queued.
from unittest.mock import patch
from contextlib import closing
import workspace
with tempfile.TemporaryDirectory() as t:
    root=Path(t).resolve()
    with patch.multiple(workspace, DATA=root, DATABASE=root/'threadmark.sqlite3', PROJECTS=root/'projects'):
        lib=workspace.Library()
        raw=b'fixture original audio stays on disk'
        try:
            lib.queue_state({'paused':True})
            row=lib.import_recording('fixture.wav',{'model':'rapid','speakers':1,'language':'en'},len(raw),lambda p:p.write_bytes(raw))
            key=row['id']
            lib.update(key,stage='Preparing audio',status='working',progress=1)
            # Simulate a crash with an unpaused queue without letting the
            # fixture worker race the database: no notification is sent.
            with closing(lib.db()) as db, db:db.execute("INSERT OR REPLACE INTO preferences VALUES('queue-paused','0')")
        finally:
            lib.stop();lib.worker.join(10)
        lib=workspace.Library()
        try:
            current=lib.metadata(key)
            assert current['status']=='queued' and current['stage']=='Recovered · resume queue'
            assert lib.original_path(key).read_bytes()==raw and lib.queue_state()['paused']
            print("PASS interrupted 1% job recovers as queued without changing original audio",flush=True)
        finally:
            lib.stop();lib.worker.join(10)
# Exercise the inference decoder itself, including stereo pipe stalls. This is
# separate from the MP3 playback and waveform helpers above.
sys.path.insert(0, str(app/'engine'))
from media_decode import decode_to, decode_chunks
from contextlib import closing
def cmd(code):return [sys.executable,'-u','-c',code]
with tempfile.TemporaryFile() as out:
    t0=time.monotonic()
    try:decode_to(cmd('import time;time.sleep(30)'),out,timeout=.6)
    except ValueError as e:assert 'stopped making progress' in str(e)
    else:raise AssertionError('silent decoder stall')
    assert time.monotonic()-t0<4
with tempfile.TemporaryFile() as out:
    t0=time.monotonic()
    try:decode_to(cmd("import os,time;os.write(1,b'abc');time.sleep(30)"),out,timeout=.6)
    except ValueError as e:assert 'stopped making progress' in str(e)
    else:raise AssertionError('partial decoder stall')
    assert time.monotonic()-t0<4 and os.fstat(out.fileno()).st_size==3
with tempfile.TemporaryFile() as out:
    notes=[]
    decode_to(cmd("import os,time\nfor _ in range(5):os.write(1,b'abcd');time.sleep(.2)"),out,notes.append,timeout=.7)
    assert os.fstat(out.fileno()).st_size==20 and notes[-1]==20
with closing(decode_chunks(cmd("import os,time;os.write(1,b'abcdefgh');time.sleep(30)"),8,timeout=.6)) as chunks:
    assert next(chunks)==b'abcdefgh'
    try:next(chunks)
    except ValueError as e:assert 'stopped making progress' in str(e)
    else:raise AssertionError('stereo pipe stall')
assert b''.join(decode_chunks(cmd("import os;os.write(1,b'12345678abcdefgh')"),8,timeout=4))==b'12345678abcdefgh'
if shutil.which(FFMPEG) or Path(FFMPEG).is_file():
    with tempfile.TemporaryDirectory() as td:
        source=Path(td)/'fixture.wav'
        with wave.open(str(source),'wb') as f:
            f.setparams((1,2,16000,0,'NONE','not compressed'))
            f.writeframes(b''.join(struct.pack('<h',int(5000*math.sin(i*.1))) for i in range(32000)))
        before=source.read_bytes()
        command=[FFMPEG,'-v','error','-nostdin','-i',str(source),'-ac','1','-ar','16000','-f','f32le','-']
        with tempfile.TemporaryFile() as out:
            decode_to(command,out)
            assert os.fstat(out.fileno()).st_size==32000*4
        assert source.read_bytes()==before
print('PASS mono/stereo inference decoder stall, ongoing progress and actual PCM',flush=True)
