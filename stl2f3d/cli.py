"""Command line: STL -> recipe -> Fusion -> .f3d"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid

HOME = os.path.join(os.path.expanduser("~"), ".stl2f3d")
JOBS = os.path.join(HOME, "jobs")
RUN = os.environ.get("STL2F3D_RUN")              # set when the button in Fusion started this
RESTART = False                                  # --restart-fusion


def tell(stage, name, **more):
    """Progress for the button in Fusion."""
    if RUN:
        print("@" + json.dumps(dict(more, stage=stage, name=name)), flush=True)


def alive():
    p = os.path.join(HOME, "addin.alive")
    return os.path.exists(p) and time.time() - os.path.getmtime(p) < 15


def fusion_exe():
    """The starter with an .ini beside it. Each version of Fusion has a copy of it too, but that one only shows an error."""
    base = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Autodesk", "webdeploy", "production")
    found = [p[:-4] for p in glob.glob(os.path.join(base, "*", "FusionLauncher.exe.ini")) if os.path.exists(p[:-4])]
    found = found or glob.glob(os.path.join(base, "*", "Fusion360.exe"))
    return max(found, key=os.path.getmtime) if found else None


def running():
    """Is Fusion there at all, busy or not?"""
    if os.name != "nt":
        return True
    try:
        q = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Fusion360.exe", "/NH"], capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return "Fusion360.exe" in q.stdout
    except (OSError, subprocess.SubprocessError):
        return True


class Crashed(RuntimeError):
    pass


def hangs(patience):
    """Fusion is there, but the add-in gives no sign of life for this many seconds."""
    end = time.time() + patience
    while time.time() < end:
        if alive() or not running():
            return False
        time.sleep(1)
    return True


def end_fusion():
    """Only with --restart-fusion: what is open in Fusion and not saved is lost."""
    print("Fusion hangs: ending it, it starts again for the next step", flush=True)
    subprocess.run(["taskkill", "/F", "/IM", "Fusion360.exe"], capture_output=True, timeout=60,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    end = time.time() + 60
    while running():
        if time.time() > end:                     # ended, but Windows cannot get rid of it: no other one starts beside it
            raise SystemExit("Fusion hangs and cannot be ended. Restart the computer, then convert the remaining files.")
        time.sleep(1)


def drop(path):
    """Delete a file, if it is still there: the add-in may take it at the very same moment."""
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False


def send(recipe, f3d, mesh, close, wait, launch=True):
    """Hand a recipe to the Fusion add-in and wait for its answer."""
    os.makedirs(JOBS, exist_ok=True)
    if not alive():
        exe = fusion_exe()
        if not launch or not exe:
            raise RuntimeError("Fusion with the STL2F3D add-in is not running")
        if RESTART and running() and hangs(180):
            end_fusion()
        if not running():                         # else it is only too busy to give a sign of life
            print("starting Fusion (sign in if it asks)...", flush=True)
            tell("fusion", "")
            subprocess.Popen([exe])
        end = time.time() + wait
        while not alive():
            if time.time() > end:
                raise RuntimeError("Fusion started, but the STL2F3D add-in did not respond. Run install.py, then check "
                                   "Utilities > Add-Ins in Fusion.")
            time.sleep(1)
    stem = os.path.join(JOBS, uuid.uuid4().hex)
    with open(stem + ".tmp", "w", encoding="utf8") as fh:
        json.dump(dict(recipe=dict(recipe, limit=wait), f3d=f3d, mesh=mesh, close=close, run=RUN), fh)
    os.replace(stem + ".tmp", stem + ".job.json")
    end, look, last = time.time() + wait, time.time() + 20, time.time() + max(1200, 4 * wait)
    while not os.path.exists(stem + ".result.json"):
        if time.time() > look:
            look = time.time() + 10
            if not alive() and not running() and not os.path.exists(stem + ".result.json"):
                for x in (".job.json", ".running"):
                    drop(stem + x)
                raise Crashed("Fusion closed by itself while it was building this")
        if os.path.exists(stem + ".job.json") and alive():       # Fusion is busy with somebody else's part, or shows a question
            end = min(last, time.time() + wait)
        if time.time() > end:
            open(stem + ".cancel", "w").close()   # do not leave Fusion working for nobody
            if drop(stem + ".job.json"):          # nobody has started on it. Else the add-in reads the note
                drop(stem + ".cancel")
            elif RESTART and hangs(120):          # a step it never comes back from
                end_fusion()
                for x in (".running", ".cancel"):
                    drop(stem + x)
                raise Crashed("Fusion got stuck while it was building this")
            raise RuntimeError("Fusion did not finish within %d s; it may be showing a dialog" % wait)
        time.sleep(0.5)
    for k in range(40):
        try:
            with open(stem + ".result.json", encoding="utf8") as fh:
                res = json.load(fh)
            break
        except PermissionError:                   # just written: a virus scanner may still be holding it
            if k == 39:
                raise
            time.sleep(0.5)
    try:
        drop(stem + ".result.json")
    except PermissionError:
        pass
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stl2f3d", description="Rebuild an STL or 3MF as a parametric Fusion design (.f3d).")
    ap.add_argument("stl", metavar="file", nargs="*", help=".stl or .3mf files, or folders of them")
    ap.add_argument("--files-from", metavar="list.txt", help="read file names from a text file, one per line")
    ap.add_argument("-o", "--output", help=".f3d to write, or a folder when there are several files (default: next to the original)")
    ap.add_argument("-r", "--recipe", help="where to save the JSON recipe (default: next to the output, or not at all when several files "
                                           "are converted in place)")
    ap.add_argument("--recursive", action="store_true", help="look in the folders inside a folder too")
    ap.add_argument("--overwrite", action="store_true", help="with several files: replace .f3d files that are there already")
    ap.add_argument("--always", action="store_true", help="write an .f3d for shapes that cannot be rebuilt too: it holds the mesh itself")
    ap.add_argument("--report", help="with several files: save a table of the results (.csv)")
    ap.add_argument("--unit", default="mm", choices=["mm", "cm", "m", "in", "ft"], help="units of an STL (a 3MF states its own)")
    ap.add_argument("--recipe-only", action="store_true", help="recognise features but do not use Fusion")
    ap.add_argument("--keep-orientation", action="store_true", help="do not square a tilted part to the axes")
    ap.add_argument("--limit", type=float, default=0.1, help="allowed deviation in mm (default 0.1)")
    ap.add_argument("--max-angle", type=float, default=31.0, help="largest facet-to-facet angle still treated as a curve")
    ap.add_argument("--close", action="store_true", help="close the Fusion document afterwards")
    ap.add_argument("--patience", type=int, default=240, help="seconds to go on trying other ways of building one part (default 240)")
    ap.add_argument("--think", type=int, default=0, help="no more than about this many seconds to look for the best history of one part. Without it a part "
                                                         "gets all the time it needs: until it is right, or until going on no longer helps")
    ap.add_argument("--restart-fusion", action="store_true", help="for long runs: end Fusion when it hangs and start it again. Designs that are "
                                                                  "open in it and not saved are lost")
    ap.add_argument("--wait", type=int, default=300, help="seconds to wait for Fusion; parts with many features get more")
    a = ap.parse_args(argv)
    global RESTART
    RESTART = a.restart_fusion
    for out in (sys.stdout, sys.stderr):          # file names may hold anything
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
    if a.files_from:
        with open(a.files_from, encoding="utf-8-sig") as fh:
            a.stl += [q.strip() for q in fh if q.strip()]
    if not a.stl:
        ap.error("name at least one file or folder")
    os.environ["STL2F3D_THINK"] = str(a.think or 400)             # the workers read it as well
    os.environ["STL2F3D_PATIENT"] = "0" if a.think else "1"
    mesh = lambda q: q.lower().endswith((".stl", ".3mf"))
    files = []
    for f in a.stl:
        if not os.path.isdir(f):
            files.append(f)
        elif a.recursive:
            files += sorted(os.path.join(d, q) for d, _, qs in os.walk(f) for q in qs if mesh(q))
        else:
            files += sorted(os.path.join(f, q) for q in os.listdir(f) if mesh(q))
    if not files:
        print("error: no .stl or .3mf files there", file=sys.stderr)
        return 2
    if len(files) == 1 and not os.path.isdir(a.stl[0]) and not a.files_from:
        if a.output and os.path.isdir(a.output):
            a.output = os.path.join(a.output, os.path.splitext(os.path.basename(files[0]))[0] + ".f3d")
        return guarded(files[0], a, None, {})
    if a.output:
        os.makedirs(a.output, exist_ok=True)
    stem = lambda f: os.path.splitext(os.path.basename(f))[0]
    goals, used = {}, {}
    for f in files:                               # part.stl and part.3mf, or the same name from two folders
        base = os.path.join(a.output, stem(f)) if a.output else os.path.splitext(f)[0]
        key, ext = lambda q: os.path.normcase(os.path.abspath(q)), os.path.splitext(f)[1][1:].lower()
        names = [base] + ["%s (%s)" % (base, ext)] * (used.get(key(base)) != ext) + ["%s (%d)" % (base, k) for k in range(2, len(files) + 2)]
        q = next(q for q in names if key(q) not in used)
        goals[f], used[key(q)] = q + ".f3d", ext
    goal = goals.get
    todo, same, seen, RESULTS[:] = [], {}, {}, []
    for f in files:
        if not a.recipe_only and not a.overwrite and os.path.exists(goal(f)):
            RESULTS.append(dict(file=f, status="skipped", note="an .f3d of that name exists"))
            continue
        try:
            with open(f, "rb") as fh:
                h = hashlib.file_digest(fh, "sha256").hexdigest()
        except OSError as e:                      # locked or gone meanwhile: the others need not wait for it
            RESULTS.append(dict(file=f, status="failed", note="%s: %s" % (type(e).__name__, e)))
            print("error: %s: %s" % (f, e), file=sys.stderr)
            continue
        if h in seen and not a.recipe_only:       # the same file again: convert once, copy the result
            same.setdefault(seen[h], []).append(f)
        else:
            seen[h] = f
            todo.append(f)
    # Recognition runs side by side; Fusion builds the results one after the other.
    from concurrent.futures import ThreadPoolExecutor
    cores = os.cpu_count() or 2
    side = max(1, min(4, cores // 8))             # files at a time; they share the cores
    os.environ.setdefault("STL2F3D_WORKERS", str(max(1, cores * 2 // 3 // side)))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    code = 2 if any(r["status"] == "failed" for r in RESULTS) else 0
    STOPPING.clear()
    with ThreadPoolExecutor(side) as ex:
        jobs = [(f, ex.submit(recognise, f, a, dict(part=i + 1, of=len(todo)))) for i, f in enumerate(todo)]
        try:
            for i, (f, job) in enumerate(jobs):
                print("\n== %s (%d of %d)" % (stem(f), i + 1, len(todo)), flush=True)
                b = argparse.Namespace(**vars(a))
                b.output, b.close = goal(f), True
                b.recipe = None if a.output or a.recipe_only else ""      # in place: only the .f3d
                at = dict(part=i + 1, of=len(todo))
                tell("recognise", stem(f), file=f, **at)
                code = max(code, guarded(f, b, job, at))
                done = next((r for r in RESULTS if r["file"] == f), None)
                for g in same.get(f, []):
                    if done and done.get("f3d"):
                        try:
                            shutil.copyfile(done["f3d"], goal(g))
                            RESULTS.append(dict(done, file=g, f3d=goal(g), note="same file as " + f))
                        except OSError as e:
                            code = max(code, 2)
                            RESULTS.append(dict(file=g, status="failed", note="could not copy the .f3d: %s" % e))
                    elif done:
                        RESULTS.append(dict(done, file=g))
                for r in RESULTS:
                    if r["file"] in [f] + same.get(f, []):
                        tell("file", stem(r["file"]), result=r)
                if a.report:
                    table(a.report)
        except BaseException:                     # stopped from outside: the others need not go on
            STOPPING.set()
            for _, job in jobs:
                job.cancel()
            with GUARD:
                running_ones = list(BUSY)
            for q in running_ones:
                end(q)
            raise
    if a.report:
        table(a.report)
    tell("end", "", results=RESULTS)
    print("\nSummary")
    for r in RESULTS:
        m = " (%.3f mm, %.1f%%)" % (r["max"], 100 * r["within"]) if r.get("max") is not None else ""
        print("  %-50s %s%s" % (stem(r["file"]), r["status"], m))
    count = lambda s: sum(r["status"] == s for r in RESULTS)
    print("  %d files: " % len(RESULTS) + ", ".join("%d %s" % (count(s), s) for s in dict.fromkeys(r["status"] for r in RESULTS)))
    return code


RESULTS = []                                      # one entry per file of a run over several


def table(path):
    import csv
    with open(path + ".tmp", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "result", "largest difference mm", "surface within limit %", "features", "hair-thin faces", "f3d", "note"])
        for r in RESULTS:
            w.writerow([r["file"], r["status"], r.get("max", ""), round(100 * r["within"], 2) if r.get("within") is not None else "",
                        r.get("features", ""), r.get("thin", ""), r.get("f3d", ""), r.get("note", "")])
    try:
        os.replace(path + ".tmp", path)
    except PermissionError:                       # open in Excel: it is written after the next file
        print("the report could not be updated, is it open somewhere?", file=sys.stderr)


BUSY, GUARD, STOPPING = set(), threading.Lock(), threading.Event()             # recognitions that are running; no new ones, please


def end(q):
    """Stop a recognition and its workers"""
    if q.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(q.pid), "/T", "/F"], capture_output=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if q.poll() is None:
            q.kill()
        q.wait(5)
    except (OSError, subprocess.TimeoutExpired):  # it was ending already
        pass


def so_far(path, text, at):
    """A search may take an hour: what it has found until now is news, too"""
    if text.strip().startswith("so far "):
        tell("think", os.path.splitext(os.path.basename(path))[0], file=path, note=text.strip()[7:], **at)


def recognise(path, a, at={}):
    """Recognition in a process of its own -> recipe with its alternatives."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = os.path.join(d, "r.json")
        cmd = [sys.executable, "-m", "stl2f3d.convert", os.path.abspath(path), r, a.unit, str(int(not a.keep_orientation)), str(a.max_angle), str(a.limit)]
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        errors, late = open(os.path.join(d, "errors.txt"), "w+", encoding="utf8", errors="replace"), threading.Event()
        with errors:
            with GUARD:
                if STOPPING.is_set():
                    raise RuntimeError("stopped")
                q = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=errors, text=True, errors="replace")
                BUSY.add(q)
            watch = threading.Timer(10 * a.think, lambda: (late.set(), end(q))) if a.think else None
            try:
                if watch:
                    watch.daemon = True
                    watch.start()
                with q.stdout:
                    for line in q.stdout:
                        so_far(path, line, at)
                q.wait()
            finally:
                if watch:
                    watch.cancel()
                with GUARD:
                    BUSY.discard(q)
            if late.is_set():
                raise RuntimeError("no history found in %d minutes; this looks like a sculpted shape" % round(10 * a.think / 60))
            errors.seek(0)
            err = errors.read()
        if q.returncode or not os.path.exists(r):
            raise RuntimeError((err.strip().splitlines() or ["recognition failed"])[-1])
        with open(r, encoding="utf8") as fh:
            return json.load(fh)


def guarded(path, a, job, at):
    """one(), but a bad file must not stop the rest."""
    try:
        return one(path, a, job.result() if job else None, at)
    except Exception as e:
        from .mesh import MeshError
        if not isinstance(e, (RuntimeError, OSError, MeshError)):      # a mistake of this program, not of the file
            import traceback
            traceback.print_exc()
            e = RuntimeError("%s: %s" % (type(e).__name__, e))
        if a.always and not a.recipe_only and not isinstance(e, Taken) and as_mesh(path, a, "%s" % e):
            return 1
        why = str(e) if isinstance(e, RuntimeError) else "%s: %s" % (type(e).__name__, e)
        print("error: " + why, file=sys.stderr)
        RESULTS.append(dict(file=path, status="failed", note=why))
        tell("result", os.path.splitext(os.path.basename(path))[0], error=why, **at)
        return e.code if isinstance(e, Stopped) else 2


def as_mesh(path, a, why):
    """No usable history: an .f3d that holds the mesh itself, so that there is something to model over."""
    from .mesh import load, write_stl
    out = os.path.abspath(a.output or os.path.splitext(path)[0] + ".f3d")
    src = os.path.join(HOME, "mesh%d.stl" % os.getpid())
    try:
        m = load(path, a.unit, strict=False)[0]
        write_stl(src, m.V, m.F)
        res = send(dict(mesh=src, name="Mesh of " + os.path.basename(path)), out, None, a.close, a.wait)
    except Exception as e:
        print("the mesh could not be saved either: %s" % e, file=sys.stderr)
        return False
    finally:
        if os.path.exists(src):
            os.remove(src)
    if not res.get("exported"):
        print("the mesh could not be saved either: %s" % res.get("error", ""), file=sys.stderr)
        return False
    print("no usable history (%s)\nsaved the mesh itself: %s" % (why.strip().splitlines()[-1] if why.strip() else "?", out))
    RESULTS.append(dict(file=path, status="mesh only", f3d=out, note=why.strip().splitlines()[-1] if why.strip() else ""))
    return True


def publish(src, dst):
    """Put a finished file in its place all at once: a drive that goes away half way must not leave half a file there"""
    part = "%s.%s.part" % (dst, uuid.uuid4().hex[:8])
    try:
        shutil.copyfile(src, part)
        if os.path.getsize(part) != os.path.getsize(src):
            raise OSError("only part of %s could be written" % dst)
        os.replace(part, dst)
    finally:
        drop(part)


class Stopped(RuntimeError):
    """Nothing came out; code is the exit code."""

    def __init__(self, text, code):
        super().__init__(text)
        self.code = code


class Taken(Stopped):
    """There is a file in the way that may be somebody's work"""


def one(path, a, ready, at):
    """Convert one file. ready: its recipe, if recognition has already run. at: its place among several files."""
    from .convert import convert, describe, straightened
    from .mesh import MeshError
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.abspath(a.output or os.path.splitext(path)[0] + ".f3d")
    rpath = None if a.recipe == "" else os.path.abspath(a.recipe or os.path.splitext(out)[0] + ".recipe.json")
    where = lambda q: os.path.normcase(os.path.realpath(q))
    if len({where(q) for q in (path, out, rpath) if q}) < 2 + bool(rpath):
        raise Taken("the original, the design and the recipe need different names", 2)
    if not a.recipe_only and not a.overwrite and not at and os.path.exists(out):
        raise Taken("%s is there already; it is only replaced with --overwrite" % out, 2)
    try:
        if ready:
            rec, m = ready, straightened(path, a.unit, ready["rotation"])
        else:
            tell("recognise", name, file=path, **at)
            rec, m, _ = convert(path, a.unit, not a.keep_orientation, a.max_angle, a.limit, lambda s: (print("  " + s, flush=True), so_far(path, s, at)))
    except (MeshError, OSError) as e:
        raise Stopped(str(e), 2)
    others = [r for r in rec.pop("alternatives", []) if r["features"]]
    keep(rpath, rec)
    print(describe(rec), flush=True)
    if a.recipe_only:
        dev = rec["deviation"] or {}
        RESULTS.append(dict(file=path, status="recognised" if rec["complete"] else "recognised in part", max=dev.get("max"),
                            within=dev.get("within"), features=len(rec["features"])))
        return 0 if rec["complete"] else 1
    if not rec["features"]:
        raise Stopped("no features were recognised; this looks like a sculpted or scanned shape", 1)
    from . import verify
    from .convert import loss, by_coverage
    from .mesh import load
    os.makedirs(HOME, exist_ok=True)
    best, clean, hung, mark = None, 0, [], uuid.uuid4().hex[:12]       # its own names: an earlier part may still be on its way in Fusion
    builds = []
    plan, k = Ways(rec, others, budget=a.patience), -1
    while True:
        step = plan.next()
        if step is None:
            break
        k, (label, variant) = k + 1, step
        # several runs may share Fusion, and after a hang it may still hold the files of the last try
        tmp, mesh = (os.path.join(HOME, "%s_%s_%d%s" % (n, mark, k, x)) for n, x in (("try", ".f3d"), ("result", ".stl")))
        for p in (mesh, tmp):
            if os.path.exists(p):
                os.remove(p)
        if k:
            print("Fusion: trying again with %s" % label, flush=True)
        tell("build", name, file=path, attempt=k + 1, **at)
        try:
            res = send(dict(variant, strict=True), tmp, mesh, a.close or best is not None, max(a.wait, 120 + 3 * work(variant["features"])))
        except RuntimeError as e:
            hung.append(str(e))
            if len(hung) < 2 and (isinstance(e, Crashed) or "did not finish" in str(e)) and plan.drop():     # this history is too much for Fusion, another may not be
                print("Fusion: %s; leaving that history" % e, flush=True)
                continue
            if best is None:
                raise Stopped(str(e), 3)
            print("error: %s" % e, file=sys.stderr)
            break
        if "error" in res:
            hung.append("Fusion error:\n" + res["error"])
            if len(hung) < 3 and plan.drop():
                print("Fusion: %s; leaving that history" % (res["error"].strip().splitlines() or ["error"])[-1], flush=True)
                continue
            if best is None:
                raise Stopped(hung[-1], 3)
            print("Fusion error:\n" + res["error"], file=sys.stderr)
            break
        dev = None
        if os.path.exists(mesh):
            try:
                built, holes = load(mesh, strict=False)
                # where a thread was left out, its place is measured like any other
                gone = {f["id"] for f in res["failed"]}
                there = dict(variant, features=[f for f in variant["features"] if f["type"] != "thread" or f["id"] not in gone])
                dev = verify.compare(m, built, verify.thread_zone(there), limit=a.limit, dense=True)
                if holes and "open edges" in " ".join(holes):
                    res["log"].append("Fusion's mesh of the result has %s" % ", ".join(h for h in holes if "open" in h))
            except MeshError as e:
                res["log"].append("could not measure the Fusion result: %s" % e)
        res["exported"] = bool(res.get("exported") and os.path.isfile(tmp) and os.path.getsize(tmp) > 0)
        # the finished body decides; a thread that is missing is one, however shallow it would have been
        good = bool(dev and dev["max"] <= a.limit and res["exported"] and not any(f["type"] == "thread" for f in res["failed"]))
        if dev and not (res["ok"] and dev["max"] <= a.limit):
            print("Fusion: attempt %d is off by up to %.3f mm (%.1f%% within %g mm) near %s%s" % (
                k + 1, dev["max"], 100 * dev["within"], a.limit, dev["spots"][:3], "; " + "; ".join(t.strip() for t in res["log"] if "could not be done" in t or t.startswith("  "))
                if res["log"] else ""))
        plan.result(dev, bool(res["failed"]) or any("could not be done" in t for t in res["log"]), good)
        if not res["exported"]:                   # nothing to hand over, however well it fits
            hung.append("Fusion did not save the .f3d")
            print("Fusion: attempt %d could not be saved" % (k + 1))
            if plan.drop():
                continue
            break
        if variant.get("slits"):                  # as wide as a hair on purpose
            res["thin"] = []
        thin = len(res.get("thin", []))           # hairs left where a cut just misses a wall
        # as in the search: steps count as well as what is off; then the cleaner body and the history that built completely
        odd = (variant.get("deviation") or {}).get("absurd", 0.0)           # more faces than the part has, and the like
        if dev:
            dev["absurd"] = odd
        score = (-round(odd + loss(dev["within"] if dev else 0, variant.get("cost", len(variant["features"])), good, dev["max"] if dev else 9.0), 1), -thin if good else 0, -round(dev["max"], 2) if dev else -99,
                 not res["failed"], -len(variant["features"]))
        builds.append((score, res, dev, variant, tmp, good))
        # Preserve all saved attempts. An intermediate one may win after the
        # best measured coverage rises and disqualifies a shorter history.
        best = by_coverage(builds, lambda x: x[2], lambda x: x[0], reverse=True)[0]
        if good:
            clean += 1
            if thin <= 2 or clean >= 3:
                break
            print("Fusion: attempt %d is right, but has %d hair-thin faces" % (k + 1, thin))
    if best is None:
        raise Stopped(hung[-1] if hung else "nothing could be built", 3)
    _, res, dev, rec, tmp, good = best
    print("Fusion: %d of %d features, %d timeline steps, %.1f s" % (res["built"], res["total"], res["timeline"], res["seconds"]))
    if res.get("thin"):
        print("  %d hair-thin face%s: %s" % (len(res["thin"]), "s" * (len(res["thin"]) > 1), ", ".join(
            "%.4f x %.3g mm%s" % (w, L, " at " + by if by else "") for w, L, *_, by in res["thin"][:4])))
    if res["loose_sketches"]:
        print("  not fully constrained: " + ", ".join(res["loose_sketches"]))
    for t in res["log"]:
        print("  note: " + t)
    for f in res["failed"]:
        print("  FAILED %s: %s" % (f["name"], f["error"]))
    if dev:
        print("  measured in Fusion after %d tr%s: max deviation %.3f mm, %.1f%% within %g mm" % (plan.tried, "y" if plan.tried == 1 else "ies", dev["max"], 100 * dev["within"], a.limit))
        for p in dev["spots"][:4]:
            print("  differs near (%s)" % ", ".join("%g" % v for v in p))
    poor, plain = a.always and (not dev or dev["within"] < 0.75), None
    if poor and as_mesh(path, a, "the rebuilt part matches only %.0f%% of the surface" % (100 * dev["within"] if dev else 0)):
        res["exported"], plain = False, out if os.path.exists(out) else None
    elif res.get("exported") and os.path.exists(tmp):
        publish(tmp, out)
        print("saved: " + out)
        keep(rpath, rec)                          # the recipe that was actually used
        RESULTS.append(dict(file=path, status="matches" if good else "close" if dev and dev["within"] > 0.99 else "partly right",
                            max=dev["max"] if dev else None, within=dev["within"] if dev else None, features=len(rec["features"]), f3d=out, thin=len(res.get("thin", [])),
                            note="turned square to the axes" if rec["rotation"] else ""))
    dev = dev or {}
    tell("result", name, good=good, max=dev.get("max"), within=dev.get("within"), spots=dev.get("spots", [])[:3], limit=a.limit,
         built=res["built"], total=res["total"], failed=[f["name"] for f in res["failed"]],
         f3d=out if res.get("exported") else plain, mesh_only=bool(plain), **at)
    for q in glob.glob(os.path.join(HOME, "try_%s_*.f3d" % mark)) + glob.glob(os.path.join(HOME, "result_%s_*.stl" % mark)):
        try:
            os.remove(q)
        except OSError:                           # still open in Fusion; the add-in clears old ones away
            pass
    return 0 if good else 1


def work(feats):
    """How many sketches and features Fusion has to make; every section of a loft is a sketch of its own."""
    return sum(1 + len(f.get("mids", [])) for f in feats)


def keep(path, rec):
    if path:
        with open(path, "w", encoding="utf8") as fh:
            json.dump(rec, fh, indent=1)
        print("recipe: " + path)


class Ways:
    """Ways to build the part in Fusion. Each history (the planned one and its alternatives) comes with
    several fillet orders. The next try is taken from the history that has come closest so far, and an
    order that did well for one history is tried early on the others."""

    def __init__(self, rec, others, most=14, each=5, budget=1e9):
        from .convert import loss
        self.loss = loss
        self.end = time.time() + budget
        self.most, self.each, self.tried, seen = most, each, 0, set()
        self.queues, self.score, self.count, self.known = [], [], [], {}
        self.hope, self.cost, self.odd, self.reached = [], [], [], 9e9
        for h, r in enumerate([rec] + others):
            q = []
            for label, v in fillet_orders(r):
                key = json.dumps(v["features"], sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    q.append((label, v, len(r["features"])))
            if q:
                self.queues.append(q)
                self.score.append(None)
                self.count.append(0)
                d, c = r.get("deviation"), r.get("cost", len(r["features"]))
                self.cost.append(c)
                self.odd.append((d or {}).get("absurd", 0.0))
                # not measured: worth one try. The same with some steps made in another way: that is for where Fusion refuses the
                # first one, and it promises to come out right then, not just as nearly right as that was planned to be
                self.hope.append(d.get("absurd", 0.0) + self.loss(d["within"], c, bool(r.get("complete") or r.get("remedy")), d["max"]) if d else 0.0)
        self.at, self.label, self.best, self.idle = 0, "", (0, -9e9), 0

    def drop(self):
        """No more tries with the history that was last given out -> are there others?"""
        self.queues[self.at] = []
        return any(self.queues)

    def next(self):
        """-> (label, recipe), or None when there is nothing left worth trying."""
        left = [h for h, q in enumerate(self.queues) if q]
        if not left or self.tried >= self.most or self.tried > 1 and time.time() > self.end:
            return None
        if self.tried >= 2 and self.best[0] < 0.8:    # nowhere near: another order will not save it, another history might
            left = [h for h in left if self.score[h] is None]
            if not left or sum(s is not None for s in self.score) > 2:       # three that are nowhere near: that is how it is
                return None
        # give up when nothing has helped for a while, sooner the further off it is
        if self.idle >= (6 if self.best[0] > 0.995 else 4 if self.best[0] > 0.95 else 2) and all(s is not None for s in self.score[:3]):
            return None
        # another history only if it promises to come closer than what was reached already; to build one that is
        # sure to be worse wastes time and looks strange to whoever is watching
        left = [h for h in left if self.score[h] is not None or not h or self.hope[h] < self.reached - 1]
        if not left:
            return None
        left = [h for h in left if self.count[h] < self.each] or left
        # every history gets one look, but the planned one gets two before the next is opened
        fresh = [h for h in left if self.score[h] is None]
        known = [h for h in left if self.score[h] is not None]
        if fresh and (not known or self.tried >= 2 * fresh[0]):
            self.at = fresh[0]
        else:
            self.at = max(known, key=lambda h: (self.score[h], -h))
        q = self.queues[self.at]
        if self.at and self.count[self.at]:       # learn from the other histories
            usual = sorted(self.known.values())[len(self.known) // 2]
            q.sort(key=lambda w: self.known.get(w[0], usual), reverse=True)
        self.count[self.at] += 1
        self.tried += 1
        self.label, v, n = q.pop(0)
        if self.at:
            return "another history (%d features)%s" % (n, ", " + self.label if self.label else ""), v
        return self.label, v

    def result(self, dev, refused, good=False):
        s = (dev["within"], -dev["max"]) if dev else (0, 0)
        if dev:
            self.reached = min(self.reached, self.odd[self.at] + self.loss(dev["within"], self.cost[self.at], good, dev["max"]))
        better = s[0] > self.best[0] + 2e-4 or s[0] > self.best[0] - 2e-4 and s[1] > 0.9 * self.best[1]
        self.best, self.idle = (max(s, self.best), 0) if better else (self.best, self.idle + 1)
        first = self.score[self.at] is None
        self.score[self.at] = s if first else max(self.score[self.at], s)
        self.known[self.label] = max(s, self.known.get(self.label, s))
        if first and refused:                    # refused edges: a simpler body helps most
            self.queues[self.at].sort(key=lambda w: "each block" not in w[0])


def right_away(head, tail, alone):
    """Put every fillet and chamfer straight after the feature that creates its edges."""
    after, last = {}, []
    for f in sorted(tail, key=lambda f: (not f["vertical"], -f["size"])):
        groups = {}
        for e in f["edges"]:
            groups.setdefault(e.get("host"), []).append(e)
        for h, es in groups.items():
            g = dict(f, edges=es, first=False)
            if alone and f["type"] == "fillet":
                g["solo"] = True
            (last if h is None else after.setdefault(h, [])).append(g)
    if not after or set(after) == {len(head) - 1}:
        return None
    out = []
    for i, f in enumerate(head):
        out.append(f)
        out += after.get(i, [])
    # ids name the features in the recipe, so blends inserted here need fresh ones
    n = max(f["id"] for f in head + tail) + 1
    names = {}
    res = []
    for f in out + last:
        if f["type"] in ("fillet", "chamfer"):
            f = dict(f, id=n)
            n += 1
            base = f["name"].split(" (")[0]
            names[base] = names.get(base, 0) + 1
            f["name"] = base if names[base] == 1 else "%s (%d)" % (base, names[base])
        res.append(f)
    return res


def rims_first(rec, head, tail):
    """Round the rims of openings before the edges around them -> (recipe or None, whether some
    rounding reaches such a rim, so that it has to roll over it)."""
    cuts = {f["id"] for f in head if f.get("op") == "cut"}
    rims, rest, n = [], [], max(f["id"] for f in rec["features"]) + 1
    for f in tail:
        a = [e for e in f["edges"] if e.get("host") in cuts]
        b = [e for e in f["edges"] if e.get("host") not in cuts]
        if a and b:
            rims.append(dict(f, edges=a, id=n, name=f["name"] + " rims"))
            rest.append(dict(f, edges=b))
            n += 1
        elif a or b:
            (rims if a else rest).append(f)
    if not rims or not rest or rims + rest == tail:
        return None, False
    spots = lambda e: [e["p"]] + (e.get("along") or [])
    near = lambda p, q, d: sum((x - y) ** 2 for x, y in zip(p, q)) < d * d
    touching = any(near(p, q, f["size"] + g["size"]) for g in rims for f in rest for e in f["edges"] for h in g["edges"]
                   for p in spots(e) for q in spots(h))
    return dict(rec, features=head + rims + rest), touching


def fillet_orders(rec):
    """one_body_orders() for a part of one or more bodies: the same idea is tried on all bodies at once."""
    bodies, last = [], 0
    for f in rec["features"]:                     # a pattern without a number belongs to the body before it
        last = f.get("body", last)
        bodies.append(last)
    order = list(dict.fromkeys(bodies))
    if len(order) < 2:
        yield from one_body_orders(rec)
        return

    def renumber(fs, at=0):
        """ids, and what refers to them, as 0, 1, 2... from `at` on"""
        num = {f["id"]: at + i for i, f in enumerate(fs)}
        out = []
        for f in fs:
            f = dict(f, id=num[f["id"]])
            if "of" in f:
                f["of"] = [num[i] for i in f["of"] if i in num]
            if "edges" in f:
                f["edges"] = [dict(e, host=num.get(e["host"])) if e.get("host") is not None else e for e in f["edges"]]
            out.append(f)
        return out
    ways = []
    for b in order:
        own = renumber([f for f, k in zip(rec["features"], bodies) if k == b])
        ways.append(dict((label, v["features"]) for label, v in one_body_orders(dict(rec, features=own))))
    for label in dict.fromkeys(k for w in ways for k in w):
        fs = []
        for w in ways:
            fs += renumber(w.get(label) or next(iter(w.values())), len(fs))      # a body without this idea: as planned
        yield label, dict(rec, features=fs) if label else rec


def one_body_orders(rec):
    """The recipe as planned, then alternatives a designer might have used. They only differ
    in how roundings that meet at a corner take turns, and in whether they run on round it."""
    late = [f for f in rec["features"] if f.get("late")]       # cuts that come after the roundings
    if late:
        for label, v in one_body_orders(dict(rec, features=[f for f in rec["features"] if not f.get("late")])):
            n = max(f["id"] for f in v["features"]) + 1
            yield label or "round bites cut last", dict(v, features=v["features"] + [dict(f, id=n + i) for i, f in enumerate(late)])
        return
    yield "", rec
    F = rec["features"]
    blend = lambda f: f["type"] in ("fillet", "chamfer")
    start = max((i for i, f in enumerate(F) if not blend(f)), default=-1) + 1
    head, tail = F[:start], F[start:]
    if sum(len(f["edges"]) for f in tail) < 2:
        return
    rims, touching = rims_first(rec, head, tail)
    if touching:
        yield "the rims of openings first", rims
    corners = [f for f in tail if f["vertical"]]
    if corners and len(corners) < len(tail):      # else a bevel on top runs on round the corners
        yield "corners rounded last", dict(rec, features=head + [f for f in tail if not f["vertical"]] + corners)
    lone = lambda f: f["type"] == "fillet" and (f["vertical"] or f.get("first"))
    solo = lambda f: dict(f, solo=True) if f["type"] == "fillet" else f
    yield "corner fillets that stop at their own edge", dict(rec, features=head + [solo(f) if f["vertical"] else f for f in tail])
    joint = []                                   # equal roundings that meet at a corner belong in one step
    for f in sorted(tail, key=lambda f: -f["size"]):
        g = next((g for g in joint if (g["type"], g["size"], g["size2"]) == (f["type"], f["size"], f["size2"]) and not {"variable"} & (set(f) | set(g))), None)
        if g:
            g["edges"] = g["edges"] + f["edges"]
            g["vertical"] = False
        else:
            joint.append(dict(f, first=False))
    if len(joint) < len(tail):
        yield "equal fillets in one step", dict(rec, features=head + joint)
    if any(f.get("first") for f in tail):
        ends = [f for f in tail if not lone(f)] + sorted((solo(f) for f in tail if lone(f)), key=lambda f: bool(f.get("first")))
        yield "every corner fillet stopping at its own edge, corners first", dict(rec, features=head + ends)
    yield "every fillet stopping at its own edge", dict(rec, features=head + [solo(f) for f in tail])
    if len(joint) < len(tail):
        yield "equal fillets in one step, each stopping at its own edge", dict(rec, features=head + [solo(f) for f in joint])
    for alone in (False, True):
        early = right_away(head, tail, alone)
        if early:
            yield "each block rounded as soon as it is made" + (", edge by edge" if alone else ""), dict(rec, features=early)
    order = sorted((dict(f, first=False) for f in tail), key=lambda f: (-f["size"], not f["vertical"]))
    yield "the fillets in a different order", dict(rec, features=head + order)
    cuts = {f["id"] for f in head if f.get("op") == "cut"}
    inner = lambda f: all(e.get("host") in cuts for e in f["edges"])
    order = sorted((dict(f, first=False) for f in tail), key=lambda f: (not f["vertical"], not inner(f), f["size"]))
    yield "inner corners before outer ones", dict(rec, features=head + order)
    order = sorted((dict(f, first=False) for f in tail), key=lambda f: (not f["vertical"], -f["size"]))
    yield "corner fillets first", dict(rec, features=head + order)
    if rims and not touching:
        yield "the rims of openings first", rims
