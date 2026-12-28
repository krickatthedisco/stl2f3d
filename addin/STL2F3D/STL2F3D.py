"""Fusion add-in: Insert > STL to Parametric, plus a job folder used by the command line."""
import glob
import importlib
import json
import os
import threading
import time
import traceback

import adsk
import adsk.core
import adsk.fusion

from . import builder, construct, panel

HOME = os.path.join(os.path.expanduser("~"), ".stl2f3d")
JOBS = os.path.join(HOME, "jobs")
EVENT, CMD = "stl2f3d_job", "stl2f3d_import"
WHAT = ("Files, open here", "Files, save as .f3d", "Whole folder, save as .f3d")
handlers, stop_flag, worker = [], threading.Event(), None
current, stopped = None, set()                    # the conversion started from the button; cancelled ones


def app():
    return adsk.core.Application.get()


def drop(path):
    """Delete a file that may be gone already"""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


read = {}                                         # when the parts of this add-in were last written


def renew(*parts):
    """Load those again that were updated while Fusion is running: no restart is needed"""
    for m in parts:
        t = os.path.getmtime(m.__file__)
        if read.get(m.__name__) != t:
            importlib.reload(m)
            read[m.__name__] = t


class JobHandler(adsk.core.CustomEventHandler):
    busy = False

    def notify(self, args):
        if JobHandler.busy:                         # a build lets events through while it works
            return
        JobHandler.busy = True
        try:
            self.work()
        finally:
            JobHandler.busy = False

    def work(self):
        for name in sorted(os.listdir(JOBS)):
            if not name.endswith(".job.json"):
                continue
            path = os.path.join(JOBS, name)
            mine = path[:-len(".job.json")] + ".running"
            try:
                os.replace(path, mine)              # claim it once
                with open(mine, encoding="utf8") as fh:
                    job = json.load(fh)
            except OSError:
                continue
            if job.get("run") not in stopped:
                try:
                    renew(construct, builder)
                    adsk.stl2f3d_job = path[:-len(".job.json")]
                    res = builder.build(job["recipe"], job.get("f3d"), job.get("mesh"), job.get("close", False))
                except builder.Cancelled:
                    drop(mine)
                    drop(path[:-len(".job.json")] + ".cancel")
                    continue
                except Exception:
                    res = dict(ok=False, error=traceback.format_exc())
                done = path[:-len(".job.json")] + ".result.json"
                with open(done + ".tmp", "w", encoding="utf8") as fh:
                    json.dump(res, fh)
                os.replace(done + ".tmp", done)
            drop(mine)


def watch():
    beat, k, said = os.path.join(HOME, "addin.alive"), 0, None
    while not stop_flag.wait(1.0):
        try:
            if k % 4 == 0:                          # the command line takes it for gone after 15 seconds
                with open(beat, "w") as fh:
                    fh.write("1")
            k += 1
            if any(n.endswith(".job.json") for n in os.listdir(JOBS)):
                app().fireCustomEvent(EVENT, "")
        except Exception as e:                      # a full disk, say: once in the log, not every second
            if str(e) != said:
                said = str(e)
                app().log("stl2f3d: " + said)
    drop(beat)


class Created(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        cmd = args.command
        inp = cmd.commandInputs
        inp.addTextBoxCommandInput("about", "", "Rebuilds each mesh as sketches and features. "
                                   "Hard parts can take several minutes.", 3, True)
        d = inp.addDropDownCommandInput("what", "Convert", adsk.core.DropDownStyles.TextListDropDownStyle)
        for i, u in enumerate(WHAT):
            d.listItems.add(u, i == 0)
        d.tooltip = "Saved files get the name of the original and go into the same folder."
        b = inp.addBoolValueInput("deep", "Subfolders", True, "", True)
        b.isVisible = False
        b = inp.addBoolValueInput("replace", "Replace old", True, "", False)
        b.isVisible = False
        b.tooltip = "Convert files again that have an .f3d of the same name already, and replace it."
        d = inp.addDropDownCommandInput("unit", "Units", adsk.core.DropDownStyles.TextListDropDownStyle)
        for i, u in enumerate(("mm", "cm", "m", "in", "ft")):
            d.listItems.add(u, i == 0)
        d.tooltip = "An STL file does not say which unit it uses. A 3MF file does, so this is ignored for it."
        cmd.isExecutedWhenPreEmpted = False
        cmd.setDialogMinimumSize(330, 230)
        cmd.setDialogInitialSize(360, 260)
        cmd.okButtonText = "Choose..."
        for h, ev in ((Execute(), cmd.execute), (Changed(), cmd.inputChanged)):
            ev.add(h)
            handlers.append(h)


class Changed(adsk.core.InputChangedEventHandler):
    def notify(self, args):
        if args.input.id == "what":
            k = args.input.selectedItem.index
            args.inputs.itemById("deep").isVisible = k == 2
            args.inputs.itemById("replace").isVisible = k > 0


class Execute(adsk.core.CommandEventHandler):
    def notify(self, args):
        ui = app().userInterface
        try:
            if current and not current.over:
                ui.messageBox("A conversion is still running.", panel.TITLE)
                return
            inp = args.command.commandInputs
            unit, k = inp.itemById("unit").selectedItem.name, inp.itemById("what").selectedItem.index
            how = dict(unit=unit, save=k > 0, deep=k == 2 and inp.itemById("deep").value, replace=inp.itemById("replace").value)
            if k == 2:
                dlg = ui.createFolderDialog()
                dlg.title = "Choose a folder with STL or 3MF files"
                if dlg.showDialog() == adsk.core.DialogResults.DialogOK:
                    post("start", dict(how, files=[dlg.folder]))
                return
            dlg = ui.createFileDialog()
            dlg.title, dlg.filter, dlg.isMultiSelectEnabled = "Choose STL or 3MF files", "Mesh files (*.stl;*.3mf)", True
            if dlg.showOpen() == adsk.core.DialogResults.DialogOK:
                post("start", dict(how, files=list(dlg.filenames)))
        except Exception:
            ui.messageBox(traceback.format_exc(), panel.TITLE)


def post(kind, data):
    """Queue something for Fusion's main thread, outside any command."""
    app().fireCustomEvent(EVENT + "_ui", json.dumps([kind, data]))


class UiEvent(adsk.core.CustomEventHandler):
    def notify(self, args):
        global current
        try:
            kind, data = json.loads(args.additionalInfo)
            if kind == "start":
                renew(panel)
                current = panel.Run(HOME, data, post)
            elif current:
                current.handle(kind, data)
                if current.over:
                    stopped.add(current.id)
                    if len(stopped) > 200:         # only the latest can still have jobs waiting
                        stopped.clear()
                        stopped.add(current.id)
        except Exception:
            if current:
                current.over = True
            app().userInterface.messageBox(traceback.format_exc(), panel.TITLE)


def tidy():
    """Answers nobody collected, left by command lines that were stopped."""
    old = [os.path.join(JOBS, n) for n in os.listdir(JOBS)]
    for pat in ("try*.f3d", "result*.stl", "mesh*.stl", os.path.join("menu", "*.txt")):      # and unfinished builds
        old += glob.glob(os.path.join(HOME, pat))
    for p in old:
        try:
            if os.path.isfile(p) and time.time() - os.path.getmtime(p) > 7200:
                os.remove(p)
        except OSError:
            pass


def run(context):
    global worker
    try:
        os.makedirs(JOBS, exist_ok=True)
        adsk.stl2f3d_guarded = True                 # builds may now let events through
        tidy()
        for m in (construct, builder, panel):
            importlib.reload(m)
            read[m.__name__] = os.path.getmtime(m.__file__)
        a, ui = app(), app().userInterface
        for eid, cls in ((EVENT, JobHandler), (EVENT + "_ui", UiEvent)):
            a.unregisterCustomEvent(eid)
            ev = a.registerCustomEvent(eid)
            h = cls()
            ev.add(h)
            handlers.append(h)
        old = ui.commandDefinitions.itemById(CMD)
        if old:
            old.deleteMe()
        c = ui.commandDefinitions.addButtonDefinition(
            CMD, "STL to Parametric", "Rebuild STL or 3MF files as editable sketches and features.",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons"))
        h = Created()
        c.commandCreated.add(h)
        handlers.append(h)
        where = ui.allToolbarPanels.itemById("InsertPanel")
        if where and not where.controls.itemById(CMD):
            where.controls.addCommand(c)
        stop_flag.clear()
        worker = threading.Thread(target=watch, daemon=True)
        worker.start()
    except Exception:
        app().log("stl2f3d failed to start:\n" + traceback.format_exc())


def stop(context):
    try:
        stop_flag.set()
        if current and not current.over:
            current.cancel()
        ui = app().userInterface
        where = ui.allToolbarPanels.itemById("InsertPanel")
        for x in (where.controls.itemById(CMD) if where else None, ui.commandDefinitions.itemById(CMD)):
            if x:
                x.deleteMe()
        app().unregisterCustomEvent(EVENT)
        app().unregisterCustomEvent(EVENT + "_ui")
    except Exception:
        pass
