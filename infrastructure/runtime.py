"""Build the local Windows runtime in recovered/runtime. Never run on user data.

Uses only the published 10.4 file map, official CPython and exact binary wheel
versions. The signing key and the user's live installation are never needed.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from zipfile import ZipFile

BASE = Path('Threadmark-10.4-Update-from-10.3.zip')
BASE_DIGEST = 'e5596c7c5af2c58f377187bb43a63cd4bd882b58c8bc4f5d4c8ba645dce8f056'
PYTHON = '3.12.10'
MSVC = '14.51.36231'
MSVC_WHEEL = '89f70d1a37bb64164cdb09d02dd82d6b1400e1310be2995b4ed5a9f23efe2222'
ROOT = Path('recovered').resolve()
RUNTIME = ROOT / 'runtime'
FFMPEG = 'site/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url):
    for n in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                require(response.url.startswith('https://'), 'Unexpected redirect')
                return response.read()
        except OSError:
            if n == 2:
                raise
            time.sleep(2 ** n)


def filemap():
    require(digest(BASE.read_bytes()) == BASE_DIGEST, 'Incorrect 10.4 recovery delta')
    with ZipFile(BASE) as archive:
        doc = json.loads(archive.read('manifest.json'))
    result = {path[8:]: (size, sha) for path, size, sha, _ in doc['files']
              if path.startswith('runtime/')}
    require(len(result) == 7176 and doc['version'] == '10.4', 'Wrong runtime inventory')
    return result


def install(filenames, dest):
    """Download wheels in one operation. Never install build-time transitive deps."""
    subprocess.run([sys.executable, '-m', 'pip', '--isolated', '--disable-pip-version-check',
                    'download', '--only-binary=:all:', '--no-deps', '--retries', '4',
                    '--timeout', '90', '--index-url', 'https://pypi.org/simple',
                    '--dest', str(dest), *filenames], check=True)
    return sorted(dest.glob('*.whl'))


def restore(tmp):
    expected = filemap()
    done = set()
    differences = []
    inventory = []
    stage = tmp / 'runtime'

    def write(name, data, *, generated=False):
        if name not in expected:
            return
        # Only paths in the hash-pinned inventory can reach disk.
        if (len(data), digest(data)) != expected[name]:
            require(generated, '10.4 runtime content mismatch: ' + name)
            differences.append(name)
        target = stage / name
        if name in done:
            require(target.read_bytes() == data, 'Conflicting wheel paths: ' + name)
            return
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
        done.add(name)

    print('Restoring CPython', PYTHON, 'amd64', flush=True)
    embedded = tmp / 'embedded.zip'
    embedded.write_bytes(fetch(f'https://www.python.org/ftp/python/{PYTHON}/python-{PYTHON}-embed-amd64.zip'))
    with ZipFile(embedded) as archive:
        for name in archive.namelist():
            if name in expected and '/' not in name and not name.startswith('vcruntime') and not name.endswith('._pth'):
                write(name, archive.read(name))
    # Overlap's ONNX Runtime must be selected by its own worker, never by
    # every interpreter. The sherpa worker uses a different native library.
    write('python312._pth', b'python312.zip\r\n.\r\n..\r\n..\\engine\r\nsite\r\n', generated=True)

    pins = {}
    for name in expected:
        m = re.fullmatch(r'(site|overlap)/([\w.]+)-([0-9.]+)\.dist-info/METADATA', name)
        if m:
            group, project, version = m.groups()
            pins[project.lower()] = (group, version)
    require(len(pins) == 35 and pins['sherpa_onnx_core'] == pins['sherpa_onnx'], 'Incomplete dependency pins')
    requirements = [f'{project}=={version}' for project, (_, version) in sorted(pins.items())]
    print('Restoring', len(requirements), 'pinned wheels and MSVC', MSVC, flush=True)
    wheels = install([*requirements, f'msvc-runtime=={MSVC}'], tmp / 'wheels')
    require(len(wheels) == len(pins) + 1, 'Missing runtime wheel')
    for wheel in wheels:
        project, version, _ = wheel.name.lower().split('-', 2)
        inventory.append(wheel.name + ' SHA256 ' + digest(wheel.read_bytes()))
        with ZipFile(wheel) as archive:
            if project == 'msvc_runtime':
                require(version == MSVC and inventory[-1].endswith(MSVC_WHEEL), 'Incorrect Microsoft runtime wheel')
                for key in archive.namelist():
                    name = PurePosixPath(key).name.lower()
                    if name.startswith(('msvcp', 'concrt', 'vcomp', 'vcruntime')) and name.endswith('.dll') and name in expected:
                        write(name, archive.read(key))
                    elif name.startswith(('license', 'licence')) and not key.endswith('/'):
                        write('msvc-runtime-LICENSE.txt', archive.read(key), generated=True)
                continue
            group, pin = pins[project]
            require(version == pin, 'Wheel version mismatch: ' + wheel.name)
            # Merge the shared sherpa_onnx/ tree from both wheel distributions.
            # Retain the original isolated layout including sympy's .data tree.
            for key in archive.namelist():
                name = group + '/' + key
                if name not in expected:
                    name = group + '/' + re.sub(r'^[^/]+\.data/(?:purelib|platlib)/', '', key)
                if name in expected:
                    write(name, archive.read(key), generated=name.endswith('.dist-info/RECORD'))
    for name in expected:
        if name.endswith('.dist-info/INSTALLER'):
            write(name, b'pip\n')
        if name.endswith('.dist-info/REQUESTED'):
            write(name, b'')

    print('Checking licence texts and runtime inventory', flush=True)
    for licence, filename, identifier in [('GPL-3', 'GPLv3', 'gpl-3.0'),
                                           ('LGPL-3', 'LGPLv3', 'lgpl-3.0'),
                                           ('LGPL-2.1', 'LGPLv2.1', 'lgpl-2.1')]:
        name = 'FFmpeg-' + licence + '.txt'
        fallback = None
        for url in [f'https://raw.githubusercontent.com/FFmpeg/FFmpeg/n9.0.2/COPYING.{filename}',
                    f'https://raw.githubusercontent.com/FFmpeg/FFmpeg/n8.0/COPYING.{filename}']:
            try:
                data = fetch(url)
            except OSError:
                continue
            if digest(data) == expected[name][1]:
                fallback = data
                break
            if b'GENERAL PUBLIC LICENSE' in data[:180] and abs(len(data) - expected[name][0]) < 400:
                fallback = fallback or data
        require(fallback is not None, 'Missing licence: ' + name)
        write(name, fallback, generated=True)
    notices = [
        'Threadmark Windows runtime | Reconstructed component inventory',
        'CPython ' + PYTHON + '  https://www.python.org/  See LICENSE.txt',
        'Microsoft Visual C++ runtime redistributed by msvc-runtime ' + MSVC + '. See msvc-runtime-LICENSE.txt.',
        'FFmpeg https://ffmpeg.org/ supplied with imageio-ffmpeg and PyAV. See FFmpeg-*.txt.',
        'Wheel licences and upstream notices are included under site/ and overlap/.',
        'See also the Notices directory in the application root.', '', *inventory,
    ]
    write('Third-party-notices.txt', ('\n'.join(notices) + '\n').encode(), generated=True)
    missing = sorted(set(expected) - done)
    require(not missing, f'{len(missing)} missing files: {missing[:25]}')
    print(f'{len(done)} runtime paths verified, regenerated metadata and text differences: {differences}', flush=True)
    # The Windows sklearn distributor explicitly loads its own .libs directory.
    # Use the verified MSVC release matching this app for both requested DLLs.
    dlls=stage/'site/sklearn/.libs'
    dlls.mkdir(parents=True,exist_ok=True)
    for filename in ('vcomp140.dll','msvcp140.dll'):
        (dlls/filename).write_bytes((stage/filename).read_bytes())
    stage.rename(RUNTIME)


def verify():
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    python = RUNTIME / 'python.exe'
    for label, code in [
        ('base', 'import sys, ssl, sqlite3, ctypes, pathlib; assert sys.flags.isolated; '
         'assert sys.version.split()[0] == "3.12.10"; '
         'import numpy, scipy, sklearn, docx, av, ctranslate2, faster_whisper, imageio_ffmpeg; '
         'print(sys.version, "CPU inference:", ctranslate2.get_supported_compute_types("cpu"))'),
        ('speaker', 'import os, pathlib, sys; dlls = os.add_dll_directory(str(pathlib.Path(sys.executable).parent / "site/sherpa_onnx/lib")); import sherpa_onnx'),
        ('overlap', 'import sys, pathlib; sys.path.insert(0, str(pathlib.Path(sys.executable).parent / "overlap")); '
         'import onnxruntime; assert "CPUExecutionProvider" in onnxruntime.get_available_providers()')
    ]:
        print('Smoke test:', label, flush=True)
        subprocess.run([str(python), '-B', '-c', code], cwd=ROOT, check=True, timeout=180, env=env)
    subprocess.run([str(RUNTIME / FFMPEG), '-version'], cwd=ROOT, check=True, timeout=30)


def main():
    require(sys.platform == 'win32' and sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32,
            'Choose a Windows x64 runner and setup-python 3.12 x64')
    require(ROOT.is_dir() and not RUNTIME.exists(), 'Run after source recovery into a fresh recovered/ tree')
    require(len(str(ROOT)) + 165 < 260, 'Use a short Windows checkout path for native extensions')
    with tempfile.TemporaryDirectory(dir=ROOT.parent, prefix='tm-') as temp:
        restore(Path(temp))
    verify()
    print('Embedded Windows runtime verified', flush=True)


if __name__ == '__main__':
    main()
