"""Reopen .f3d files in Fusion and edit one parameter: python tests/reopen.py file.f3d [param expression]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stl2f3d.cli import send
r = send(dict(inspect=os.path.abspath(sys.argv[1]), change=sys.argv[2:4] or None), None, None, True, 90)
print(json.dumps(r, indent=None))
