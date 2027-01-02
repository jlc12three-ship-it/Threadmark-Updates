"""Build and qualify 12.0.1 from the verified 12.0 Windows installer.

Use separate, pinned checkouts for the original packaging tools (toolbox)
and the live 12.0 channel (channel). Evaluation audio and external speech
models never enter the packaging directory.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from overlay import apply

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "infrastructure"
ORIGINAL = ROOT / "baseline/App"
APP = ROOT / "recovered"
OUT = ROOT / "out"
CHANNEL = ROOT / "channel"
BASE = "12.0"
TARGET = "12.0.1"
PRIOR_HASH = "e2f4a15b53ef1929242617d48c4c94e64358ca9e2506dccfe46b4ec693730263"


def toolchain():
    """Configure the frozen 11.0.1 packaging tools for this release."""
    shutil.copytree(ROOT / "toolbox/infrastructure", HERE)

    def fix(name, old, new):
        path = HERE / name
        source = path.read_text(encoding="utf8")
        if old not in source:
            raise ValueError(f"Unexpected source in {name}: missing {old!r}")
        path.write_text(source.replace(old, new), encoding="utf8", newline="\n")

    fix("build.py", "    apply(APP)", "    # The release overlay has already been applied.")
    fix("build.py", "Threadmark-11.0.1-Setup.exe", f"Threadmark-{TARGET}-Setup.exe")
    fix("desktop.manifest", "11.0.1.0", f"{TARGET}.0")
    fix("Desktop.cs", "11.0.1.0", f"{TARGET}.0")
    fix("SetupCore.cs", 'DisplayVersion = "11.0.1"', f'DisplayVersion = "{TARGET}"')
    # The next patch exists only in the synthetic update and rollback tests.
    fix("verify.py", "11.0.2.0", "12.0.2.0")
    fix("verify.py", "11.0.1.0", f"{TARGET}.0")
    fix("verify.py", "'11.0.1'", repr(TARGET))
    fix("verify.py", "ROOT/'from-10.3.release'", "ROOT/'channel/from-10.3.release'")
    fix("verify.py", "    from delta import create\n    create(table)", "    return table")
    fix("cycle.py", "11.0.2", "12.0.2")
    fix("cycle.py", "11.0.1", TARGET)
    fix("cycle.py", 'with patch.object(feed.http.client,"HTTPSConnection",Connection):', 'with patch.object(feed.http.client,"HTTPSConnection",Connection), patch.dict(os.environ,{"ODDWORKS_ACTION":"check"}):')
    fix("cycle.py", 'if not path.is_file() or "__pycache__" in path.parts:continue', 'if not path.is_file() or "__pycache__" in path.parts or "default_models" in path.parts:continue')
    fix("gui_verify.py", "11.0.1", TARGET)
    fix("gui_verify.py", "'dist/Threadmark-", "'out/Threadmark-")
    sys.path.insert(0, str(HERE))


def baseline():
    from build import sha

    prior = CHANNEL / f"Threadmark-{BASE}-Update-from-11.9.zip"
    assert sha(prior) == PRIOR_HASH
    with zipfile.ZipFile(prior) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    assert manifest["base"] == "11.9" and manifest["version"] == BASE
    assert manifest["product"] == "Threadmark/windows-x64/preview-v1"
    old = {k: (n, h) for k, n, h, _ in manifest["files"]}
    installer = json.loads((ROOT / "baseline/inventory.json").read_bytes())
    expected = {
        f["path"][4:]: (f["size"], f["sha256"])
        for f in installer["files"] if f["path"].startswith("App/")
    }
    assert len(old) == len(manifest["files"]) and old == expected
    return manifest["product"], old


def delta(table, product, old):
    from build import sha

    # Installer-only model assets are not duplicated into each versioned build.
    table = {k:v for k,v in table.items() if not k.startswith("default_models/")}
    assert set(old) <= set(table) and set(table)-set(old) == {"engine/model_policy.py", "engine/media_decode.py"}
    assert all(table[k] == old[k] for k in old if k.startswith(
        ("runtime/", "models/", "analysis_models/", "engine/assets/")))
    assert table["release.py"] != old["release.py"]
    archive = OUT / f"Threadmark-{TARGET}-Update-from-{BASE}.zip"
    rows = []
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=8) as pack:
        for path, (size, digest) in sorted(table.items()):
            changed = old.get(path) != (size, digest)
            if changed:
                pack.write(APP / path, "changes/" + path)
            rows.append([path, size, digest, changed])
        manifest = dict(product=product, base=BASE, version=TARGET, files=rows)
        pack.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
    assert archive.stat().st_size < 2_000_000
    with zipfile.ZipFile(archive) as pack:
        assert pack.testzip() is None
    # Apply with the installed 11.9 client and check every resulting file.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp) / "new"
        script = """from pathlib import Path
import sys
from desktop_updates import probe
from update_package import materialise
materialise(Path.cwd(), Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], probe)
"""
        subprocess.run(
            [ORIGINAL / "runtime/python.exe", "-B", "-X", "utf8", "-c", script,
             archive, dest, BASE, TARGET],
            cwd=ORIGINAL, timeout=440, check=True)
        assert all((dest / k).stat().st_size == n and sha(dest / k) == h
                   for k, (n, h) in table.items())
    meta = dict(base=BASE, version=TARGET, size=archive.stat().st_size, sha256=sha(archive))
    (OUT / "delta.json").write_text(json.dumps(meta), encoding="utf8")
    print("DELTA", json.dumps(meta), sum(row[-1] for row in rows),
          "files changed. Full upgrade and launch probe passed", flush=True)
    return meta


def build():
    if not __debug__ or os.environ.get("GITHUB_ACTIONS") != "true" or os.name != "nt":
        raise RuntimeError("Requires a Windows Actions runner with assertions enabled")
    toolchain()
    product, old = baseline()
    shutil.copytree(ORIGINAL, APP)
    apply(APP)
    ffmpeg = next((APP / "runtime/site/imageio_ffmpeg/binaries").glob("ffmpeg*.exe"))
    subprocess.run([APP/"runtime/python.exe","-B","-X","utf8","-u", ROOT/"startup120/test_media_preparation.py", APP],cwd=APP,check=True,timeout=120,env=dict(os.environ,FFMPEG=str(ffmpeg)))
    subprocess.run([APP/"runtime/python.exe","-B","-X","utf8","-u", ROOT/"startup120/test_startup.py", APP],cwd=APP,check=True,timeout=60)
    subprocess.run([APP/"runtime/python.exe","-B","-X","utf8","-u", ROOT/"startup120/bench_launch.py", ORIGINAL, APP],cwd=APP,check=True,timeout=300)
    subprocess.run([APP/"runtime/python.exe","-B","-X","utf8","-u", ROOT/"startup120/provision_defaults.py", APP],cwd=APP,check=True,timeout=2400)
    import verify
    import gui_verify
    from build import sha, EXE

    table = verify.main()
    update = delta(table, product, old)
    setup_hash = sha(EXE)
    assert EXE.with_suffix(".exe.sha256").read_text(encoding="ascii").split() == [setup_hash, EXE.name]
    os.environ["EXPECTED_SETUP"] = setup_hash
    gui_verify.main()
    print("PASS clean GUI setup and recovery on Windows", flush=True)
    # The diagnostic runs after packaging to keep scratch files out of both downloads.
    ffmpeg = next((APP / "runtime/site/imageio_ffmpeg/binaries").glob("ffmpeg*.exe"))
    subprocess.run([APP / "runtime/python.exe", "-B", "-X", "utf8", "desktop_check.py"],
                   cwd=APP, timeout=480, check=True, env=dict(os.environ, FFMPEG=str(ffmpeg)))
    print("PASS bundled offline demo and processing dependencies", flush=True)
    subprocess.run([APP/"runtime/python.exe","-B","-X","utf8","-u", ROOT/"startup120/test_models.py", APP],cwd=APP,check=True,timeout=1200)
    print("VERIFIED", json.dumps(dict(setup=setup_hash, size=EXE.stat().st_size, delta=update)),
          flush=True)


if __name__ == "__main__":
    build()
