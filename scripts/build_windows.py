"""Build the installer and portable ZIP from the same smoke-tested Windows runtime."""

import argparse
from email import message_from_bytes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import urllib.request
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PYTHON_VERSION = "3.13.17"
# Windows embeddable package (64-bit) at https://www.python.org/downloads/release/python-31317/
PYTHON_SHA256 = "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38"
GITHUB_ASSET_LIMIT = 2 * 1024**3


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def long_windows_path(path: Path) -> Path:
    value = str(path)
    if value.startswith("\\\\?\\"):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def reuse_runtime(archive, expected, staging, wheel):
    """Offline rebuilds may reuse dependencies, never an old LocalMind package."""
    if not expected or sha256(archive) != expected:
        raise ValueError("Runtime ZIP failed SHA-256 verification.")
    prefix = "LocalMind/runtime/"
    packages = prefix + "Lib/site-packages/"
    with ZipFile(archive) as source, ZipFile(wheel) as app:
        def requirements(z, pattern):
            meta, = [name for name in z.namelist() if name.startswith(pattern) and name.endswith(".dist-info/METADATA")]
            return sorted(message_from_bytes(z.read(meta)).get_all("Requires-Dist", []))
        if requirements(source, packages + "localmind_demo-") != requirements(app, "localmind_demo-"):
            raise ValueError("Dependencies changed; build a fresh runtime.")
        for member in source.infolist():
            name = member.filename
            if not name.startswith(prefix) or name.startswith((packages + "localmind/", packages + "localmind_demo-")):
                continue
            if "\\" in name or ":" in name or ".." in name.split("/"):
                raise ValueError("Invalid path in runtime archive.")
            source.extract(member, staging)
        app.extractall(staging / packages)


def install_dependencies(staging, ordinary_staging, runtime, wheel):
    archive = staging / "python.zip"
    url = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip"
    print(f"Downloading the CPython {PYTHON_VERSION} Windows runtime", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    if sha256(archive) != PYTHON_SHA256:
        raise SystemExit("CPython download failed SHA-256 verification.")
    with ZipFile(archive) as python_zip:
        python_zip.extractall(runtime)

    site_packages = runtime / "Lib/site-packages"
    (runtime / "python313._pth").write_text(
        "python313.zip\n.\nLib\nLib/site-packages\nimport site\n", encoding="ascii"
    )
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--no-compile", "--target",
            str(ordinary_staging / "packages"), str(wheel),
        ],
        check=True,
    )
    site_packages.parent.mkdir(exist_ok=True)
    (staging / "packages").rename(site_packages)


def build_windows_zip(wheel: Path, output: Path, version, iscc, runtime_zip=None, runtime_sha=None) -> Path:
    if sysconfig.get_platform() != "win-amd64" or sys.version_info[:2] != (3, 13):
        raise SystemExit("Building this release requires 64-bit Windows and Python 3.13.")

    system_root = Path(os.environ["SystemRoot"])
    compiler = system_root / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not compiler.is_file():
        raise SystemExit("The .NET Framework x64 C# compiler is required to build LocalMind.exe.")

    temp_parent = Path(tempfile.gettempdir()).resolve()
    # Qt wheels contain nested resources that can exceed MAX_PATH during extraction and cleanup.
    with tempfile.TemporaryDirectory(prefix="lm-", dir=long_windows_path(temp_parent)) as directory:
        staging = Path(directory)
        ordinary_staging = temp_parent / staging.name
        package = staging / "LocalMind"
        runtime = package / "runtime"
        if runtime_zip:
            reuse_runtime(runtime_zip, runtime_sha, staging, wheel)
        else:
            install_dependencies(staging, ordinary_staging, runtime, wheel)
        site_packages = runtime / "Lib/site-packages"
        # QML ships C++ linker inputs for developers. Widgets doesn't load them;
        # some of their nested paths also exceed Win32's installer rename limit.
        for obj in (site_packages / "PySide6/qml").rglob("*.obj"):
            obj.unlink()
        logo_file = ROOT / "src/localmind/desktop/assets/localmind.ico"
        shutil.copy2(ROOT / "LICENSE", package / "LICENSE")
        shutil.copy2(ROOT / "README.md", package / "README.md")
        logo = Path("docs/assets/localmind-logo.png")
        (package / logo).parent.mkdir(parents=True)
        shutil.copy2(ROOT / logo, package / logo)
        shutil.copy2(ROOT / "scripts/smoke_windows.py", runtime / "smoke_windows.py")

        # The .NET Framework tools accept the ordinary path to this shallow entry point.
        launcher = ordinary_staging / "LocalMind" / "LocalMind.exe"
        subprocess.run(
            [
                str(compiler), "/nologo", "/utf8output", "/target:winexe", "/platform:x64",
                "/reference:System.Windows.Forms.dll", f"/win32icon:{logo_file}", f"/out:{launcher}",
                str(ROOT / "scripts/LocalMindLauncher.cs"),
            ],
            check=True,
        )
        smoke_env = os.environ.copy()
        for name in ("CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
            smoke_env.pop(name, None)
        smoke_env.update(
            PATH=os.pathsep.join([str(system_root / "System32"), str(system_root)]),
            LOCALAPPDATA=str(ordinary_staging / "appdata"),
            QT_QPA_PLATFORM="offscreen",
            HF_HUB_OFFLINE="1",
            PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True",
        )
        print("Testing the packaged launcher and its runtime", flush=True)
        subprocess.run([str(launcher), "--smoke-test"], cwd=ordinary_staging, env=smoke_env, check=True, timeout=180)

        # Use the destination filesystem so the completed ZIP can be moved atomically.
        with tempfile.TemporaryDirectory(prefix="lm-zip-", dir=output.parent) as zip_directory:
            temporary_zip = Path(zip_directory) / output.name
            with ZipFile(temporary_zip, "w", compression=ZIP_DEFLATED, compresslevel=3) as release_zip:
                for path in sorted(package.rglob("*")):
                    if not path.is_file():
                        continue
                    if path.is_relative_to(site_packages):
                        relative = path.relative_to(site_packages)
                        # pip generates console scripts and installation URLs for the build machine.
                        if relative.parts[0] in {"bin", "Scripts"} or path.name == "direct_url.json":
                            continue
                    release_zip.write(path, path.relative_to(staging))
            if temporary_zip.stat().st_size >= GITHUB_ASSET_LIMIT:
                raise SystemExit("The Windows ZIP exceeds the GitHub Release asset size limit.")
            temporary_zip.replace(output)
        with ZipFile(output) as zipped:
            longest = max(len(name.removeprefix("LocalMind/")) for name in zipped.namelist())
        subprocess.run([str(iscc), "/Qp", f"/DAppVersion={version}", f"/DMaxRoot={250-longest}", f"/DLogo={logo_file}",
                        f"/DPackage={ordinary_staging / 'LocalMind'}", f"/DOutput={output.parent}",
                        str(ROOT / "scripts/localmind.iss")], check=True)
        installer = output.parent / f"LocalMind-{version}-Setup-x64.exe"
        if not installer.is_file() or installer.stat().st_size >= GITHUB_ASSET_LIMIT:
            raise ValueError("Missing or oversized setup executable.")
        return installer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Directory containing the wheel and source distribution")
    parser.add_argument("--iscc", default=shutil.which("ISCC.exe") or
                        str(Path(os.environ.get("ProgramFiles(x86)", "")) / "Inno Setup 6/ISCC.exe"))
    parser.add_argument("--runtime-zip", type=Path, help="Reuse the dependencies from a trusted previous portable release")
    parser.add_argument("--runtime-sha256", help="Verified SHA-256 of that release (required with --runtime-zip)")
    args = parser.parse_args()
    dist = args.dist.resolve()
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    wheel = dist / f"localmind_demo-{version}-py3-none-any.whl"
    source = dist / f"localmind_demo-{version}.tar.gz"
    output = dist / f"LocalMind-{version}-windows-x64.zip"
    if not wheel.is_file() or not source.is_file():
        parser.error(f"Run python -m build --outdir {dist} before packaging Windows.")

    if not Path(args.iscc).is_file():
        parser.error("Install Inno Setup 6 or pass --iscc with the path to ISCC.exe.")
    installer = build_windows_zip(wheel, output, version, Path(args.iscc).resolve(), args.runtime_zip, args.runtime_sha256)
    (dist / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in (installer, output, source)),
        encoding="ascii",
        newline="\n",
    )
    print(output)


if __name__ == "__main__":
    main()
