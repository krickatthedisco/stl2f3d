"""Started by the right-click menu in Windows Explorer: menu.pyw ACTION PATH"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from stl2f3d.window import main
    sys.exit(main(sys.argv[1:]))
except Exception:                                 # there is no console to print to
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, traceback.format_exc()[-1500:], "STL2F3D", 0x10)
