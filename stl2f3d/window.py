"""The window behind the right-click menu in Windows Explorer (see explorer.py).

Explorer starts this once for every selected file. The first one opens the window; the others leave their
file in a folder where the window finds it, so a selection of thirty files is one run, not thirty."""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid

HOME = os.path.join(os.path.expanduser("~"), ".stl2f3d")
DROP = os.path.join(HOME, "menu")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TITLE = "STL2F3D"
MESH = (".stl", ".3mf")
GATHER = 1.0                                      # seconds without another file before a run starts


def models(path, deep):
    """The model files behind one menu click."""
    if os.path.isfile(path):
        return [path] if path.lower().endswith(MESH) else []
    if not deep:
        return sorted(os.path.join(path, n) for n in os.listdir(path) if n.lower().endswith(MESH))
    return sorted(os.path.join(d, n) for d, _, ns in os.walk(path) for n in ns if n.lower().endswith(MESH))


def leave(path, action):
    """Put a request where the window looks for it."""
    os.makedirs(DROP, exist_ok=True)
    p = os.path.join(DROP, "%.6f_%s" % (time.time(), uuid.uuid4().hex))
    with open(p + ".tmp", "w", encoding="utf8") as fh:
        json.dump(dict(path=path, action=action), fh)
    os.replace(p + ".tmp", p + ".req")


def collect():
    """Requests that have come in, oldest first."""
    out = []
    for n in sorted(os.listdir(DROP)):
        if n.endswith(".req"):
            p = os.path.join(DROP, n)
            try:
                with open(p, encoding="utf8") as fh:
                    out.append(json.load(fh))
                os.remove(p)
            except (OSError, ValueError):
                pass
    return out


def only_one():
    """The lock held by the one window -> file handle, or None if another window has it."""
    os.makedirs(DROP, exist_ok=True)
    fh = open(os.path.join(DROP, "lock"), "a+")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except OSError:
        fh.close()
        return None


def goal(f):
    return os.path.splitext(f)[0] + ".f3d"


def outcome(r):
    """Status and note for one finished file, in plain words."""
    s, big = r["status"], r.get("max")
    if s == "matches":
        return "Done", "matches to within %.3g mm" % max(big or 0, 0.001)
    if s in ("close", "partly right"):
        return "Check it", "%.1f%% of the surface is right, the worst spot is off by %.2g mm" % (100 * (r.get("within") or 0), big or 0)
    if s == "mesh only":
        return "Mesh only", "no features found, the .f3d holds the mesh itself"
    if s == "skipped":
        return "Skipped", "there is an .f3d of that name already"
    why = (r.get("note") or "").strip().splitlines()[-1:] or [""]
    why = re.sub(r"^[\w.]*(Error|Exception|Stopped): ", "", why[0])
    return "Failed", why.replace(": " + r["file"], "").replace(r["file"], os.path.basename(r["file"]))


class Engine:
    """One run of the command line over a list of files, its messages arriving in a queue."""

    def __init__(self, files, replace):
        self.news, self.said, self.id = queue.Queue(), [], uuid.uuid4().hex
        os.makedirs(os.path.join(HOME, "reports"), exist_ok=True)
        self.report = os.path.join(HOME, "reports", time.strftime("%Y-%m-%d %H.%M.%S") + ".csv")
        self.list = os.path.join(DROP, self.id + ".txt")
        with open(self.list, "w", encoding="utf8") as fh:
            fh.write("\n".join(files))
        exe = sys.executable
        if os.path.basename(exe).lower() == "pythonw.exe":
            exe = os.path.join(os.path.dirname(exe), "python.exe")
        env = dict(os.environ, STL2F3D_RUN=self.id, PYTHONIOENCODING="utf8")
        cmd = [exe, "-u", "-m", "stl2f3d", "--files-from", self.list, "--always", "--close", "--report", self.report]
        self.proc = subprocess.Popen(cmd + ["--overwrite"] * bool(replace), cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if line.startswith("@{"):
                try:
                    self.news.put(json.loads(line[1:]))
                except ValueError:                # two lines that ran into each other
                    self.said = (self.said + [line])[-40:]
            elif line:
                self.said = (self.said + [line])[-40:]
        self.proc.wait()
        try:
            os.remove(self.list)
        except OSError:
            pass
        self.news.put(None)

    def stop(self):
        if self.proc.poll() is None:
            if os.name == "nt":                   # the recogniser has worker processes of its own
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.proc.kill()


class Window:
    def __init__(self, tk):
        from tkinter import ttk
        self.tk, self.root = tk, tk.Tk()
        r = self.root
        r.title(TITLE)
        try:
            r.iconbitmap(os.path.join(ROOT, "addin", "STL2F3D", "icons", "stl2f3d.ico"))
        except tk.TclError:
            pass
        k = r.winfo_fpixels("1i") / 96
        r.geometry("%dx%d" % (860 * k, 420 * k))
        r.minsize(int(520 * k), int(260 * k))
        self.waiting, self.rows, self.engine, self.quiet, self.closing = [], {}, None, None, False
        self.opened, self.total, self.done, self.report = set(), 0, 0, None
        pad = int(12 * k)
        self.head = ttk.Label(r, text="Looking for models...", anchor="w")
        self.head.pack(fill="x", padx=pad, pady=(pad, pad // 2))
        self.bar = ttk.Progressbar(r, mode="determinate", maximum=1000)
        self.bar.pack(fill="x", padx=pad)
        low = ttk.Frame(r)
        low.pack(side="bottom", fill="x", padx=pad, pady=pad)
        self.stop = ttk.Button(low, text="Cancel", command=self.close)
        self.stop.pack(side="right")
        self.table = ttk.Button(low, text="Open results table", command=lambda: self.start(self.report), state="disabled")
        self.table.pack(side="left")
        self.show = ttk.Button(low, text="Show in folder", command=self.reveal, state="disabled")
        self.show.pack(side="left", padx=pad // 2)
        box = ttk.Frame(r)
        box.pack(fill="both", expand=True, padx=pad, pady=(pad, 0))
        ttk.Style().configure("Treeview", rowheight=int(22 * k))
        self.list = ttk.Treeview(box, columns=("state", "note"), show="tree headings", selectmode="browse")
        for c, text, w, grow in (("#0", "File", 330, True), ("state", "Result", 110, False), ("note", "", 360, True)):
            self.list.heading(c, text=text, anchor="w")
            self.list.column(c, width=int(w * k), stretch=grow, anchor="w")
        scroll = ttk.Scrollbar(box, command=self.list.yview)
        self.list.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.list.pack(side="left", fill="both", expand=True)
        self.list.tag_configure("bad", foreground="#b3261e")
        self.list.tag_configure("check", foreground="#8a5a00")
        self.list.bind("<<TreeviewSelect>>", lambda e: self.show.configure(state="normal"))
        self.list.bind("<Double-1>", lambda e: self.reveal())
        r.protocol("WM_DELETE_WINDOW", self.close)
        r.after(100, self.tick)

    # -- requests from Explorer
    def tick(self):
        if self.closing:
            return
        came = collect()
        for q in came:
            try:
                self.waiting += [(f, q["action"]) for f in models(q["path"], q["action"] != "folder")]
            except OSError as e:
                self.head.configure(text=str(e))
        if came or self.quiet is None:
            self.quiet = time.time()
        if self.engine:
            self.listen()
        elif time.time() - self.quiet > GATHER:
            if self.waiting:
                self.begin()
            elif not self.rows:
                self.finish("There are no .stl or .3mf files there.")
        self.root.after(200, self.tick)

    def begin(self):
        from tkinter import messagebox
        jobs, self.waiting = dict(self.waiting), []
        files, replace = list(jobs), False
        there = [f for f in files if os.path.exists(goal(f))]
        if there:
            replace = messagebox.askyesnocancel(TITLE, "%s an .f3d of the same name next to %s. Replace %s?\n\nNo converts only the files that have none yet." % (
                ("%s already has" % os.path.basename(there[0]) if len(there) == 1 else "%d of %d files already have" % (len(there), len(files))),
                *(("it", "it") if len(there) == 1 else ("them", "them"))), parent=self.root)
            if replace is None:
                self.finish("Nothing was converted.")
                return
        self.opened = {f for f, a in jobs.items() if a == "open"}
        top = os.path.commonpath([os.path.dirname(f) for f in files]) if len({os.path.splitdrive(f)[0].lower() for f in files}) == 1 else ""
        for f in files:
            if f in self.rows:
                self.list.delete(self.rows[f])
            self.rows[f] = self.list.insert("", "end", text=os.path.relpath(f, top) if top else f, values=("Waiting", ""))
        self.total, self.done, self.t0 = len(files), 0, time.time()
        self.stop.configure(text="Cancel")
        self.head.configure(text="Starting...")
        self.engine = Engine(files, bool(replace))
        self.report = self.engine.report

    # -- messages from the engine
    def put(self, f, state, note="", tag=""):
        if f in self.rows:
            self.list.item(self.rows[f], values=(state, note), tags=(tag,) if tag else ())

    def listen(self):
        while True:
            try:
                n = self.engine.news.get_nowait()
            except queue.Empty:
                break
            if n is None:
                self.ended()
                return
            f = n.get("file")
            if n["stage"] == "fusion":
                self.head.configure(text="Starting Fusion. Sign in if it asks.")
            elif n["stage"] in ("recognise", "build"):
                part = 0.1 if n["stage"] == "recognise" else 1 - 0.4 * 0.8 ** (n["attempt"] - 1)
                self.put(f, "Working", "finding the features" if n["stage"] == "recognise" else
                         "building it in Fusion" + (", try %d" % n["attempt"] if n["attempt"] > 1 else ""))
                self.list.see(self.rows[f]) if f in self.rows else None
                self.bar.configure(value=1000 * (n.get("part", 1) - 1 + part) / max(1, n.get("of", 1)))
                self.where = "%s (%d of %d)" % (os.path.basename(f), n.get("part", 1), n.get("of", 1))
            elif n["stage"] == "file":
                self.settle(n["result"])
            elif n["stage"] == "end":
                for q in n["results"]:
                    self.settle(q)
        if getattr(self, "where", None):
            s = int(time.time() - self.t0)
            self.head.configure(text="Converting %s   %d:%02d" % (self.where, s // 60, s % 60))

    def settle(self, r):
        state, note = outcome(r)
        self.put(r["file"], state, note, {"Failed": "bad", "Check it": "check", "Mesh only": "check"}.get(state, ""))
        if r["file"] in self.opened and r.get("f3d") and os.path.exists(r["f3d"]):
            self.opened.discard(r["file"])
            self.start(r["f3d"], design=True)

    def ended(self):
        said, self.engine, self.where = self.engine.said, None, None
        states = [self.list.set(i, "state") for i in self.rows.values()]
        n = lambda s: states.count(s)
        left = n("Waiting") + n("Working")
        for f, i in self.rows.items():
            if self.list.set(i, "state") in ("Waiting", "Working"):
                self.put(f, "Failed", said[-1] if said else "stopped early", "bad")
        text = ", ".join("%d %s" % (n(s), w) for s, w in (("Done", "converted"), ("Check it", "converted but worth a look"), (
            "Mesh only", "saved as a mesh"), ("Skipped", "skipped"), ("Failed", "failed")) if n(s))
        self.finish("Finished: " + (text or "nothing converted") + (", %d not reached" % left if left else "") + ".")

    def finish(self, text):
        self.head.configure(text=text)
        self.bar.configure(value=1000 if self.rows else 0)
        self.stop.configure(text="Close")
        if self.report and os.path.exists(self.report):
            self.table.configure(state="normal")
        if not self.rows:
            self.rows[""] = self.list.insert("", "end", text="")

    # -- buttons
    def start(self, path, design=False):
        """Open a finished design in Fusion, or a table in whatever opens tables."""
        if design:
            from .cli import send

            def work():
                try:
                    send(dict(open=path), None, None, False, 120)
                except RuntimeError:
                    os.startfile(path)
            threading.Thread(target=work, daemon=True).start()
        elif path and hasattr(os, "startfile"):
            os.startfile(path)

    def reveal(self):
        pick = self.list.selection()
        f = next((f for f, i in self.rows.items() if pick and i == pick[0]), None)
        if f and os.name == "nt":
            p = goal(f) if os.path.exists(goal(f)) else f
            subprocess.Popen('explorer /select,"%s"' % os.path.normpath(p))

    def close(self):
        from tkinter import messagebox
        if self.engine:
            if not messagebox.askyesno(TITLE, "Stop converting? Files that are finished stay.", parent=self.root):
                return
            self.engine and self.engine.stop()
        self.closing = True
        self.root.destroy()


def main(argv):
    """window.py ACTION PATH, action: here (next to the original), open (and open it), folder, deep"""
    action, path = argv[0], os.path.abspath(argv[1].rstrip('"'))
    leave(path, action)
    lock = only_one()
    if lock is None:                              # the window that is open takes it from here
        return 0
    if os.name == "nt":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("stl2f3d.window")
    import tkinter
    Window(tkinter).root.mainloop()
    lock.close()
    return 0
