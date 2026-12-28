"""Install STL2F3D for this user: the program, the add-in in Fusion and, on Windows, the right-click menu in Explorer.

python install.py               everything
python install.py --no-menu     without the right-click menu
python install.py --dev         run from this folder instead of from an installed copy
python install.py --uninstall   take all of it away again

The program goes to .stl2f3d in your user folder; this folder is not needed afterwards."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.join(os.path.expanduser("~"), ".stl2f3d")
APP = os.path.join(HOME, "app")
API = os.path.join(os.environ.get("APPDATA", ""), "Autodesk", "Autodesk Fusion 360", "API", "AddIns") if os.name == "nt" else \
    os.path.expanduser("~/Library/Application Support/Autodesk/Autodesk Fusion 360/API/AddIns")
DST = os.path.join(API, "STL2F3D")
WINDOWS = os.name == "nt"


def python_in(venv):
    return os.path.join(venv, "Scripts", "python.exe") if WINDOWS else os.path.join(venv, "bin", "python")


def uninstall():
    if WINDOWS:
        from stl2f3d import explorer
        explorer.remove()
        print("removed the right-click menu")
    shutil.rmtree(DST, ignore_errors=True)
    print("removed " + DST)
    shutil.rmtree(HOME, ignore_errors=True)
    print("removed " + HOME + (" (some files are still in use)" if os.path.isdir(HOME) else ""))


def main():
    sys.path.insert(0, ROOT)
    if "--uninstall" in sys.argv:
        return uninstall()
    if sys.version_info < (3, 12):
        sys.exit("STL2F3D needs Python 3.12 or newer; this is %d.%d" % sys.version_info[:2])
    if not os.path.isdir(API):
        sys.exit("Fusion's add-in folder was not found: %s\nInstall Fusion and start it once first." % API)
    dev = "--dev" in sys.argv
    root, venv = (ROOT, os.path.join(ROOT, ".venv")) if dev else (APP, os.path.join(HOME, "venv"))
    os.makedirs(os.path.join(HOME, "jobs"), exist_ok=True)
    skip = shutil.ignore_patterns("__pycache__")
    if not dev:
        for part in ("stl2f3d", "addin"):
            shutil.rmtree(os.path.join(APP, part), ignore_errors=True)
            shutil.copytree(os.path.join(ROOT, part), os.path.join(APP, part), dirs_exist_ok=True, ignore=skip)
        shutil.copyfile(os.path.join(ROOT, "menu.pyw"), os.path.join(APP, "menu.pyw"))
    py = python_in(venv)
    if not os.path.exists(py):
        print("setting up Python packages, this takes a minute...", flush=True)
        subprocess.check_call([sys.executable, "-m", "venv", venv])
    subprocess.check_call([py, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", os.path.join(ROOT, "requirements.txt")])
    with open(os.path.join(HOME, "config.json"), "w", encoding="utf8") as fh:
        json.dump(dict(python=py, root=root), fh)
    print("installed the program in " + root)
    shutil.copytree(os.path.join(ROOT, "addin", "STL2F3D"), DST, dirs_exist_ok=True, ignore=skip)
    print("installed the add-in in " + DST)
    if WINDOWS:
        from stl2f3d import explorer
        if "--no-menu" in sys.argv:
            explorer.remove()
        else:
            explorer.install(os.path.join(venv, "Scripts", "pythonw.exe"), root)
            print("installed the right-click menu for .stl and .3mf files and for folders (on Windows 11: Show more options > STL2F3D)")
    print("Restart Fusion, or start STL2F3D once under Utilities > Add-Ins.")


if __name__ == "__main__":
    main()
