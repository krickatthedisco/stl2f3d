"""What happens after files are chosen under Insert > STL to Parametric.

The recogniser runs as a separate process and hands its builds to this add-in through the job folder, just
like on the command line: every build is measured against the mesh and other histories are tried until one
matches. Fusion stays responsive meanwhile. The best results are then opened as new designs, or saved next
to the originals when a batch was asked for."""
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
import uuid

import adsk.core
import adsk.fusion

TITLE = "STL to Parametric"


class Run:
    """One conversion. `post(kind, data)` hands work from the reading thread to Fusion's main thread."""

    def __init__(self, home, job, post):
        self.app = adsk.core.Application.get()
        self.home, self.post, self.save, self.ended, files = home, post, job["save"], None, job["files"]
        self.id, self.t0, self.over = uuid.uuid4().hex, time.time(), False
        self.results, self.said, self.where = [], [], "Starting..."
        old = os.path.join(home, "open")            # a folder for every run: another Fusion may have one going
        for q in os.listdir(old) if os.path.isdir(old) else ():
            p = os.path.join(old, q)
            if time.time() - os.path.getmtime(p) > 86400:
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
        self.out = os.path.join(old, self.id)
        os.makedirs(self.out, exist_ok=True)
        with open(os.path.join(home, "config.json"), encoding="utf8") as fh:
            cfg = json.load(fh)
        if not os.path.exists(cfg["python"]):
            raise RuntimeError("The recogniser was not found:\n%s\n\nRun install.py again." % cfg["python"])
        os.makedirs(os.path.join(home, "reports"), exist_ok=True)
        self.report = os.path.join(home, "reports", time.strftime("%Y-%m-%d %H.%M.%S") + ".csv")
        if self.save:
            self.list = os.path.join(self.out, "chosen.txt")
            with open(self.list, "w", encoding="utf8") as fh:
                fh.write("\n".join(files))
            how = ["--files-from", self.list, "--always", "--report", self.report] + ["--recursive"] * job["deep"] + ["--overwrite"] * job["replace"]
        else:
            how = [*files, "-o", self.out if len(files) > 1 else os.path.join(self.out, os.path.splitext(os.path.basename(files[0]))[0] + ".f3d")]
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
        env.update(STL2F3D_RUN=self.id, PYTHONIOENCODING="utf8")
        self.proc = subprocess.Popen(
            [cfg["python"], "-u", "-m", "stl2f3d", *how, "--unit", job["unit"], "--close"], cwd=cfg["root"], env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8",
            errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.bar = self.app.userInterface.createProgressDialog()
        self.bar.isBackgroundTranslucent = False
        self.bar.cancelButtonText = "Cancel"
        self.bar.isCancelButtonShown = True
        self.bar.show(TITLE, self.text(), 0, 100, 0)
        threading.Thread(target=self.read, daemon=True).start()
        threading.Thread(target=self.clock, daemon=True).start()

    # -- other threads -------------------------------------------------------------------------------
    def read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if line.startswith("@{"):
                self.post("news", json.loads(line[1:]))
            elif line:
                self.said = (self.said + [line])[-40:]
        self.proc.wait()
        self.post("done", None)

    def clock(self):
        while not self.over:
            time.sleep(0.5)
            self.post("tick", None)

    # -- Fusion's main thread ------------------------------------------------------------------------
    def text(self):
        s = int(time.time() - self.t0)
        return "%s\n\n%d:%02d" % (self.where, s // 60, s % 60)

    def handle(self, kind, data):
        if self.over:
            return
        if kind == "news" and data["stage"] == "end":
            self.ended = data["results"]
        elif kind == "news" and data["stage"] in ("recognise", "build", "result"):
            n, k = max(1, data.get("of", 1)), data.get("part", 1)
            head = data["name"] + (" (%d of %d)" % (k, n) if n > 1 else "")
            if data["stage"] == "recognise":
                self.where, part = "%s\nWorking out the features" % head, 0.1
            elif data["stage"] == "build":
                self.where = "%s\nBuilding it in Fusion%s" % (head, ", try %d" % data["attempt"] if data["attempt"] > 1 else "")
                part = 1 - 0.4 * 0.8 ** (data["attempt"] - 1)
            else:
                self.results.append(data)
                part = 1
            self.bar.progressValue = int(100 * (k - 1 + part) / n)
        elif kind == "news" and data["stage"] == "think":
            self.where = "%s\nWorking out the features, so far\n%s" % (data["name"], data["note"])
        if kind in ("news", "tick"):
            if self.bar.wasCancelled:
                self.cancel()
            else:
                self.bar.message = self.text()
            return
        self.over = True
        self.bar.hide()
        self.finish()

    def cancel(self):
        self.over = True
        if self.proc.poll() is None:
            if os.name == "nt":                  # the recogniser has worker processes of its own
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.proc.kill()
        self.bar.hide()

    def finish(self):
        if self.save:
            self.app.userInterface.messageBox(summary(self.ended, self.report, self.said), TITLE)
            return
        text = []
        for r in self.results:
            if r.get("f3d"):
                try:
                    self.open(r)
                except Exception:
                    r["error"] = "The finished design could not be opened: " + traceback.format_exc().strip().splitlines()[-1]
            text.append(verdict(r))
        if not self.results:
            text = ["The recogniser stopped early:\n\n" + "\n".join(self.said[-12:])]
        elif any(r.get("f3d") for r in self.results):
            text.append("Nothing has been saved yet. Save %s in Fusion to keep %s." % (
                ("the design", "it") if len(self.results) == 1 else ("the designs", "them")))
        self.app.userInterface.messageBox("\n\n".join(text), TITLE)

    def open(self, r):
        im = self.app.importManager
        doc = im.importToNewDocument(im.createFusionArchiveImportOptions(r["f3d"]))
        try:
            doc.name = r["name"]
        except RuntimeError:
            pass
        self.app.activeViewport.fit()


def summary(results, report, said):
    """The end of a batch, in a few lines."""
    if results is None:
        return "The batch stopped early:\n\n" + "\n".join(said[-12:])
    if not results:
        return "There are no .stl or .3mf files there."
    n = lambda s: sum(r["status"] == s for r in results)
    text = ["%d file%s:" % (len(results), "s" * (len(results) != 1))]
    for s, t in (("matches", "converted, matching the original"), ("close", "converted, with small differences"),
                 ("partly right", "converted only in part"), ("mesh only", "saved as a mesh, no features found"),
                 ("skipped", "skipped, an .f3d was there already"), ("failed", "failed")):
        if n(s):
            text.append("    %d %s" % (n(s), t))
    look = [r for r in results if r["status"] not in ("matches", "skipped")]
    if look:
        text += ["", "Worth a look:"] + ["    %s%s" % (os.path.basename(r["file"]), " (%.2f mm at worst)" % r["max"] if r.get("max") is not None else "") for r in look[:12]]
        if len(look) > 12:
            text.append("    and %d more" % (len(look) - 12))
    return "\n".join(text + ["", "All results: " + report])


def verdict(r):
    """What to tell the user about one part."""
    if r.get("error"):
        return "%s: could not be converted.\n%s" % (r["name"], r["error"])
    if r.get("mesh_only"):
        return "%s: no usable features were found. What opened is the mesh itself, to model over." % r["name"]
    if r["good"]:
        t = "%s: matches the original to within %s mm." % (r["name"], ("%.3f" % max(r["max"], 0.001)).rstrip("0"))
    elif r["max"] is None:
        t = "%s: built, but the result could not be measured." % r["name"]
    else:
        t = "%s: built, but it does not match everywhere. %.1f%% of the surface is within %g mm; the worst spot is off by %.2f mm." % (
            r["name"], 100 * r["within"], r["limit"], r["max"])
        if r["spots"]:
            t += "\nLook near " + ", ".join("(%s)" % ", ".join("%g" % v for v in p) for p in r["spots"][:3]) + "."
    t += "\n%d of %d features built." % (r["built"], r["total"])
    return t + "".join("\nNot built: %s" % n for n in r["failed"][:6])
