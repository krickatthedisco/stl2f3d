"""The STL2F3D submenu on right-clicked models and folders in Windows Explorer.

It is made of registry entries for the current user only, so no administrator rights are needed, and
`python install.py --uninstall` takes every one of them away again."""
import os

KEY = "STL2F3D"
FILES = (("1here", "Convert to .f3d", "here"), ("2open", "Convert and open in Fusion", "open"))
FOLDERS = (("1deep", "Convert all models, subfolders too", "deep"), ("2only", "Convert models in this folder only", "folder"))
# where the submenu hangs, what stands for the clicked item, its entries
PLACES = ((r"SystemFileAssociations\.stl\shell", "%1", FILES), (r"SystemFileAssociations\.3mf\shell", "%1", FILES),
          (r"Directory\shell", "%1", FOLDERS), (r"Directory\Background\shell", "%V", FOLDERS))
BASE = "Software\\Classes\\"


def entries(python, root):
    """[(registry path, {name: value})]"""
    icon = os.path.join(root, "addin", "STL2F3D", "icons", "stl2f3d.ico")
    out = []
    for where, item, menu in PLACES:
        top = BASE + where + "\\" + KEY
        out.append((top, {"MUIVerb": "STL2F3D", "Icon": icon, "SubCommands": ""}))
        for key, text, action in menu:
            sub = top + "\\shell\\" + key
            out.append((sub, {"MUIVerb": text, "MultiSelectModel": "Player"}))
            out.append((sub + "\\command", {"": '"%s" "%s" %s "%s"' % (python, os.path.join(root, "menu.pyw"), action, item)}))
    return out


def install(python, root):
    """python: the pythonw.exe to use; root: the folder with menu.pyw"""
    import winreg
    remove()
    for path, values in entries(python, root):
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_WRITE) as k:
            for name, v in values.items():
                winreg.SetValueEx(k, name, 0, winreg.REG_SZ, v)
    refresh()


def remove():
    """Only the keys this program made."""
    import winreg

    def drop(path):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path, 0, winreg.KEY_READ) as k:
                subs = [winreg.EnumKey(k, i) for i in range(winreg.QueryInfoKey(k)[0])]
        except FileNotFoundError:
            return
        for s in subs:
            drop(path + "\\" + s)
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, path)
    for where, _, _ in PLACES:
        drop(BASE + where + "\\" + KEY)
    refresh()


def refresh():
    """Tell Explorer that file associations changed."""
    import ctypes
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)
