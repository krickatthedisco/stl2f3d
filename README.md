# stl2f3d

**Turn STL and 3MF files into parametric Fusion designs you can actually edit**: constrained sketches,
extrusions, holes, fillets and patterns in a timeline, saved as an `.f3d` file.

Fusion can import a mesh, but what you get is a mesh, or a solid without any history. stl2f3d works out how the
part could have been drawn, has Fusion draw it that way, and then measures the finished body against your mesh,
so you know how close it is.

![An STL, and the steps it was rebuilt with: base, boss, pocket, one flute, twelve flutes, one tooth space, eight teeth](docs/steps.png)

## Is it for your model?

It is made for **mechanical, dimension-driven parts**: things somebody designed with sketches, sizes and flat
faces.

| Works well | Does not work |
|---|---|
| Brackets, mounts, plates, clamps, spacers | Miniatures, figurines, busts |
| Enclosures, boxes, lids, trays | Characters, animals, plants, terrain |
| Hubs, bobbins, shafts, gears, belt pulleys, sprockets | 3D scans and photogrammetry |
| Jigs, frames, rails, adapters | Sculpted, organic or AI-generated shapes |
| Threaded parts and springs | Lithophanes, relief art, textured surfaces |
| Frames and roll cages made of round bars | Knurls and patterns on flat or freely curved faces |
| Tyres with tread, knurled knobs and grips | |

A rule of thumb: *if you could describe the part to a machinist with a handful of dimensions, it has a good
chance. If you would have to describe it to a sculptor, it does not.* Boat hulls, wings and impellers are in between: it
lofts their skins and blades, but expect the ends and the fine details to need a hand.

Shapes it cannot rebuild are reported as such. It does not pass a poor match off as a good one.

## How good is it?

Measured in Fusion on 410 parts of printed model cars, boats, aircraft and small machines by different designers, a good half
of them with curved bodies. Many were converted several times while this was being developed; the best result of each counts:

| The rebuilt body is right (to within 0.1 mm) | Share of the parts |
|---|---|
| everywhere | 35 % |
| over at least 99 % of its surface | 42 % |
| over at least 90 % | 68 % |
| over at least 75 %, a usable start | 88 % |

Brackets, plates, spacers, wheels and gears usually match everywhere, with the few steps a person would use. Frames of
bent tubes, hulls, wings and parts with a great many fillets mostly end up between 75 and 95 %, and some below that.

## Requirements

- Windows 10 or 11
- [Autodesk Fusion](https://www.autodesk.com/products/fusion-360/personal), signed in. The free Personal
  licence is enough.
- [Python 3.13](https://www.python.org/downloads/) (tick *Add python.exe to PATH* when installing). 3.12 should do too

The code is prepared for macOS but has never been tried there.

## Install

1. Download this repository (**Code > Download ZIP**, then unpack it, or `git clone`).
2. Open a terminal in that folder and run:

       python install.py

   This puts the program, with a private Python environment, in `.stl2f3d` in your user folder, copies the add-in
   into Fusion's AddIns folder, and adds a right-click menu to Windows Explorer. It needs no administrator rights,
   and the downloaded folder can go afterwards.
3. Restart Fusion. The add-in loads with it from now on.

To check: in Fusion, **Utilities > Add-Ins** lists *STL2F3D* as running, and the **Insert** menu on the **Solid**
tab ends with **STL to Parametric**.

To update, get the new files, run `python install.py` again and restart Fusion. `python install.py --uninstall`
removes everything again, `python install.py --no-menu` leaves the right-click menu out.

There are three ways to use it: from Explorer, from inside Fusion, and from the command line. They all do the same
work, and Fusion does the building in each case, so it has to be installed and signed in. If it is not running, it
is started.

## Right-click in Windows Explorer

| Right-click on | STL2F3D menu |
|---|---|
| One or more `.stl` or `.3mf` files | **Convert to .f3d**, or **Convert and open in Fusion** |
| A folder, or the empty space inside one | **Convert all models, subfolders too**, or **Convert models in this folder only** |

On Windows 11 the menu is under **Show more options** (or hold Shift while you right-click).

Each `.f3d` lands next to its original, with the same name. A window lists the files, shows which one is being worked
on, and says how each came out:

| Result | Meaning |
|---|---|
| Done | Matches the original everywhere to within 0.1 mm |
| Check it | Rebuilt, but not right everywhere: the line says how much matches and how far off the worst spot is |
| Mesh only | No sensible history was found. The `.f3d` holds the mesh itself, to model over |
| Failed | The file could not be read. The line says why |

If some files have an `.f3d` already, it asks first whether to replace them. Files you add while it is running are
queued. **Cancel** stops at once; finished files stay. **Open results table** shows everything as a spreadsheet.

A big folder takes hours: every part gets the time it needs, seconds for a simple one and an hour or more for a
sculpted one. The list shows how far it is. The computer stays usable, but Fusion keeps opening
and closing designs, so do not work in it meanwhile.

## Use it in Fusion

1. Open the **Solid** tab and choose **Insert > STL to Parametric**.
2. Under **Convert**, choose what you want:
   - **Files, open here**: each result opens as a new design. Nothing is saved until you save it.
   - **Files, save as .f3d**: the results are saved next to the originals.
   - **Whole folder, save as .f3d**: the same for every model in a folder, with **Subfolders** if you like.
3. Set **Units** if the files are not in millimetres. An STL does not say which unit it uses. A 3MF does, so the
   setting is ignored for it.
4. Click **Choose...** and pick the files or the folder.
5. Wait. A window shows which part is being worked on and lets you cancel. A simple part takes under a minute, a
   hard one gets as long as that helps, an hour or more if need be; the window shows how far it is. You will see designs open and close: those are the attempts.
6. A message tells you how each part came out, for example:

       bracket: matches the original to within 0.004 mm.
       12 of 12 features built.

   If it is not right everywhere, it says how much of the surface matches and where to look.

Now edit it like any other design. Double-click a sketch or feature in the timeline, or open **Modify > Change
Parameters**, where the main sizes have readable names such as `Base_height`.

## Use it from the command line

For scripts, or to set the finer options. Go to the installed program first:

    cd %USERPROFILE%\.stl2f3d\app

(In PowerShell: `cd ~\.stl2f3d\app`.)

One part:

    ..\venv\Scripts\python -m stl2f3d "C:\parts\bracket.stl"

This writes `bracket.f3d` next to the STL. With `-o` you choose the place:

    ..\venv\Scripts\python -m stl2f3d "C:\parts\bracket.stl" -o "C:\designs\bracket.f3d"

A whole folder, with the results in another folder:

    ..\venv\Scripts\python -m stl2f3d "C:\parts" -o "C:\designs"

A folder with everything inside it, each `.f3d` next to its original, plus a table of the results:

    ..\venv\Scripts\python -m stl2f3d "C:\parts" --recursive --always --report "C:\parts\results.csv"

Your originals are only read. An `.f3d` that exists already is left alone unless you add `--overwrite`, so you can
stop a long run with Ctrl+C and start the same command again to carry on. A file that occurs several times is
converted once.

| Option | Meaning |
|---|---|
| `-o`, `--output` | `.f3d` to write, or a folder when there are several files. Default: next to the original |
| `--recursive` | Look in the folders inside a folder too |
| `--always` | Give shapes that cannot be rebuilt an `.f3d` as well. It holds the mesh itself, and the timeline says so |
| `--overwrite` | Replace `.f3d` files that exist already. Without it they are left alone |
| `--report file.csv` | With several files: save the results as a table, updated after every part |
| `--files-from list.txt` | Read the file names from a text file, one per line |
| `--unit in` | Units of an STL: `mm` (default), `cm`, `m`, `in`, `ft`. A 3MF states its own |
| `--limit 0.1` | Allowed difference from the mesh, in mm |
| `--keep-orientation` | Leave a tilted part tilted instead of turning it square to the axes |
| `--max-angle 31` | Raise this for very coarse meshes. A circle drawn as an octagon needs 46 |
| `--recipe-only` | Only recognise the features and write them as JSON, without Fusion |
| `-r`, `--recipe` | Where to save that JSON |
| `--close` | Close the design in Fusion when it is done. Always on for several files |
| `--think 400` | At most about this many seconds to look for the best history of one part. Without it a part gets all the time it needs: it is searched again and again, each time with more time and from what was found before, until it is right everywhere or until going on no longer helps. Simple parts take seconds, sculpted ones an hour or more. Ctrl+C takes the best one so far |
| `--patience 240` | Seconds to go on trying other ways of building one part in Fusion |
| `--wait 300` | Seconds to wait for Fusion per build. Parts with many features get more by themselves |

The exit code is 0 when everything matches, 1 when something is worth a look, 2 or 3 when it failed.

### Reading the result

    bracket: 6 features, 1 body
       1. Extrude New Body       extrude       new, sketch of 8 lines + 2 arcs, 10 mm
       2. Counterbore D5.5       hole          4 x D5.5, through, grid layout
       ...
    Fusion: 6 of 6 features, 11 timeline steps, 3.3 s
      measured in Fusion after 1 try: max deviation 0.004 mm, 100.0% within 0.1 mm

The line `measured in Fusion` is the one that counts. It compares the finished body with your mesh at some 40,000
points and near every corner. In the table and the summary:

| Result | Meaning |
|---|---|
| matches | No point is further off than the limit (0.1 mm) |
| close | More than 99% of the surface is within the limit. Usually a tiny corner where roundings meet |
| partly right | A usable start, but compare it with the mesh before you rely on it |
| mesh only | No sensible history was found. The `.f3d` holds the mesh (only with `--always`) |
| failed | The file could not be read, or Fusion could not build it. The note says why |

## Getting the best results

- **Export finely.** With a coarse mesh, the difference between a circle and a polygon is guesswork.
- **Use the original file.** Meshes that went through a repair tool or a decimator have lost the clean edges that
  give the design away.
- **The mesh has to be watertight.** Small gaps are closed, touching edges sorted out and loose scraps of surface left
  out by themselves. Repair bigger holes first, for example with Fusion's own mesh tools.
- **Check pockets after changing a height.** Every cut keeps its own depth.
- **A result that is almost right** is often quicker to finish by hand than to draw from scratch. The report lists
  the coordinates where it differs.

## What it recognises

| Fusion feature | Recognised and rebuilt |
|---|---|
| Extrude, taper, draft, rib, web, raised text | yes; also straight walls that end at a sloping face ("To Object") |
| Revolve, ball, torus | full turns, also as a stepped or tapered bore in a part that is not round itself; part turns come out as an extrude or a sweep of the same shape |
| Bars, handles, roll cages | round rods, straight, bowed or bent, as one Pipe along their centre line; the ends and holes come after |
| Sweep, pipe | round pipe (as a Pipe feature), any section along lines, arcs or a free curve, and an edge profile led round an outline |
| Twisted extrusion | yes, as a sweep with a twist angle |
| Loft | two or more sections, blended the way Fusion does it; between two plain sketches where that is enough: a slot that becomes round, a square that becomes round, a flared foot; also for a hollow with one free-form side |
| Hulls, ducts and housings | a skin and its hollows, each lofted through outlines whose corners run along smooth rails; also when one side is open, as in a boat hull with a cockpit. A bent sheet, such as a body panel, is sliced across its walls, so that a few long lofts follow it. What stands on it or is cut into it, such as a ring, a block or holes, is taken off first and added back afterwards as plain steps (also new, and not yet tried in Fusion) |
| Impellers, propellers, augers | a turned hub, with each blade lofted through sections on planes turned about the axis |
| Holes and cuts that run into each other | an opening with a ragged mouth is cut in one go, whatever stands behind the wall |
| Shell | yes |
| Hole | simple, counterbore, countersink, drill tip; also slanted, and where the rim runs over a rounded edge or up a hollow corner |
| Thread | metric (coarse and fine), inch (UNC, UNF), trapezoidal and ACME lead screws, BSP pipe threads; inside and outside, left and right hand |
| Gears | spur and helical, outside and inside teeth. The feature is named after module, teeth and pressure angle; one tooth space is cut and patterned |
| Belt pulleys, sprockets | GT2, HTD, T, AT, XL, L and MXL belts; ISO and ANSI roller chains; built like the gears, bevelled tooth ends as a chamfer |
| Knobs, splines, notched rims | the blank first, with its own fillets, then one flute and a pattern, as it would be made |
| Knurls and treads | straight, slanted and diamond knurls; tyres with rows of blocks or V-shaped lugs, keys inside a ring. The smooth body is turned, one groove or block is drawn, and a circular pattern repeats it; every row has a count of its own |
| Holes for bought parts | a hole, counterbore or pocket that fits a metric screw, a nut, a heat-set insert, a ball bearing or a NEMA motor is named after it, e.g. *M3 Counterbore*, *608 Bearing Seat* |
| Parts for vase mode | the hair-thin slits that lead the nozzle inside are closed, the plain body is recognised, and the slits are cut again at the end |
| Coil | round and rectangular wire |
| Fillet, chamfer | along lines, arcs and splines, between curved edges, as thick as the block; bevels with two different legs; fillets whose radius grows along a straight edge |
| Shapes that are two outlines meeting | one outline pulled through, the other cut across it, as with a finned plate |
| Rectangular and circular pattern, mirror | yes, also of repeated groups; notches and teeth in an outline become one cut or boss and a pattern |
| Parts that are their own mirror image | sculpted ones, such as body panels, are built as one half and finished with a Mirror of the whole body, if that gives the better result. New: checked with the recogniser's own model so far, not yet in Fusion |
| Several bodies in one file | each stays a body of its own. If one is the mirror image or a copy of another, it is made with Mirror or Copy; small differences, such as an extra hole, are added on top |
| Construction planes and axes | offset, at an angle, midway between two faces, tangent, through edges or corners, along a path; axes of round faces, along edges, where faces meet |

## Limits

- The recogniser's own check cannot see every fillet or chamfer mistake. The line
  `measured in Fusion` compares the finished body with the file, at 40,000 points and every corner:
  trust that one.
- A part is turned square to the axes only if that makes nearly all of its flat faces square; the
  report says so. `--keep-orientation` leaves it as it is.
- Weak spots: many fillets meeting on curved outlines, bodies with many internal ribs under a curved skin, and blade
  ends.
- An STL holds only the final shape. The history is a plausible one, not the original.
- Every cut keeps its own depth. If you make a block taller, check the pockets in it too.
- Sculpted and scanned shapes are flagged, not converted.
- Ovals become ellipses; other free outlines become splines with few fit points. Splines and their fit
  points are not dimensioned, so those sketches are not fully constrained.
- Where rounded edges meet, the order of the fillets matters and the mesh does not show it.
  If the first build is off, the program tries other orders in Fusion and keeps
  the best measured one. This takes about 10-30 s per try. A fillet Fusion still refuses is
  rounded earlier in the timeline if possible, else listed in the report.
- A hole may be made with circular cuts instead of a Hole feature when Fusion refuses the
  latter; the report says so.
- Not recognised: patterns along a path (the holes are made, but without the pattern), fillets whose radius
  changes along a curve, emboss on curved faces, bevel and worm gears, text as editable text (the
  letters become sketch outlines), sheet metal, forms, assemblies and joints.
- Where a thread starts on its turn is Fusion's choice, so threads are not measured.
- A loft or a sweep along a free curve has no single right answer in an STL; expect up to
  0.2 mm of difference at the ends.
- Threads that fit no standard are reported, but built as a plain cylinder.
- Fusion's API cannot create a Coil, so springs become a sweep along a helical curve.
- The mesh must be watertight, apart from small gaps.
- A build in Fusion gets a time limit (`--wait`). If fillets take too long, the last ones are left out and named, so that
  the part itself still gets done.

## If something goes wrong

| What you see | What to do |
|---|---|
| *STL to Parametric* is not in the Insert menu | **Utilities > Add-Ins**: turn *STL2F3D* on. If it is not listed, run `python install.py` again |
| *The recogniser was not found* | Run `python install.py` again |
| The right-click menu is missing | On Windows 11, look under **Show more options**. Otherwise run `python install.py` again |
| *Fusion did not finish within 300 s* | Fusion may be showing a dialog: look at its window. For big parts, use `--wait 900` |
| *Fusion closed by itself while it was building this* | Fusion crashed on that part. The program starts it again and goes on with another history or the next file. Close Fusion's error report if one is open |
| *not a readable STL file*, or *open edges* | The file is damaged or not watertight. Repair it and try again |
| The part is far too small or too large | Set the right unit: `--unit in`, or **Units** in Fusion |
| It takes very long, then *mesh only* | Most likely a sculpted shape. See the table at the top |

If a part that should work does not, please open an issue with the text the command line printed, and with the file
if you may share it.

## For developers

    STL -> surfaces -> features -> recipe (JSON) -> Fusion add-in -> .f3d

`.f3d` is a closed format, so Fusion itself writes the file. Everything else runs outside Fusion:

| Part | What it does |
|---|---|
| `stl2f3d/mesh.py`, `threemf.py` | Read and mend the mesh |
| `stl2f3d/segment.py` | Split it into planes, cylinders, cones, balls, tori and free surfaces |
| `stl2f3d/recognize.py` and its helpers | Explain the solid as features, one step at a time |
| `stl2f3d/semantics.py`, `numbers.py`, `flush.py` | Patterns, mirrors, ribs, shells; shared and rounded sizes; walls that lie exactly in one plane |
| `stl2f3d/retell.py` | Looks for a simpler history of the same body, and keeps it only if the body is the same |
| `stl2f3d/sharpen.py` | Takes all fillets off the mesh, so that a part with every edge rounded can be explained like a sharp one |
| `stl2f3d/twins.py` | Bodies that are mirror images or copies of each other |
| `stl2f3d/halves.py` | Finds the plane a part is mirrored in and builds one half and a Mirror |
| `stl2f3d/hand.py` | Builds a history the way a person does: a first body, then whatever step mends most, and at the end every step that is not needed is dropped again |
| `stl2f3d/puzzle.py`, `tiles.py` | Searches whole histories at once, with the steps of all the others to choose from (see below) |
| `stl2f3d/relief.py` | Knurls and treads: unrolls the skin of a turned part and finds what repeats |
| `stl2f3d/faces.py` | Counts faces, of the original and of the result, and says how a history begins |
| `stl2f3d/facegraph.py`, `bevels.py`, `pockets.py`, `seats.py`, `endplane.py` | Optional: features read off the neighbourhood of faces ([how to turn it on](docs/geometry-options.md)) |
| `stl2f3d/manner.py` | How a history is told: the order of its steps, corners in the sketch, bosses before openings |
| `stl2f3d/curves.py` | One arc or spline where the mesh has many short lines |
| `stl2f3d/islands.py` | Takes details off a smooth sheet before it is lofted and adds them back as plain steps |
| `stl2f3d/shells.py`, `skins.py`, `blades.py`, `rods.py`, `tube_hull.py` | Lofted skins and hollows; hubs with blades; round bars led along their centre line; hulls with flanges, decks and forks |
| `stl2f3d/toothed.py`, `hardware.py`, `helix.py` | Gears, pulleys, sprockets and knobs; names of bought parts; threads and coils |
| `stl2f3d/slits.py` | Hair-thin slits of parts made for vase mode |
| `stl2f3d/rings.py` | Puts the points of round rims back on their circles when a file was saved with rounded numbers |
| `stl2f3d/verify.py`, `unrounded.py` | Rebuild without Fusion, compare, find overlooked roundings |
| `stl2f3d/convert.py` | Try several histories side by side and keep the best |
| `stl2f3d/cli.py` | Command line; sends builds to Fusion, measures them and tries other orders |
| `stl2f3d/window.py`, `explorer.py`, `menu.pyw` | The right-click menu in Explorer and its window |
| `addin/STL2F3D` | The Fusion add-in: the button, `builder.py`, which replays a recipe, and `construct.py`, which picks planes and axes |

The two halves talk through a job folder, `%USERPROFILE%\.stl2f3d`. Nothing is sent anywhere.

### How it decides

- One solid can be drawn in many ways. If the first history does not match cleanly, the
  program works out others side by side (another build direction, cutting the solid into
  blocks that are each drawn from their best side, treating leftovers differently), checks
  each against the mesh and keeps the simplest one that fits.
- The right faces come first. The faces of the part and of what was rebuilt are counted the same way (`faces.py`), and a history with
  twice as many faces has to fit thirty percent more of the surface to win. A part glued together from many pieces and a first step
  that is only a scrap of it count against a history as well, and where more than a tenth of the surface is off, every percent counts twice. After that accuracy decides, and between histories that are equally
  good, to within 0.3 points, the shorter one.
- The order is a person's: the biggest shape, what is added to it, large before small, then what is cut out, holes, and the edges
  at the end. A step only changes places where the part stays the same. If Fusion refuses an edge at the end, the program tries it earlier.
- Every outline is drawn by several curve fitters, and the plainest drawing that stays within 0.05 mm everywhere is taken. The rounded
  corners of an outline are arcs in its sketch; fillets are for edges.
- A body whose outline grows evenly from one flat face to another is two sketches and a loft, and so is an opening that changes from
  a circle to a slot. Both sketches are drawn with the same curves in the same order, and with few points: Fusion's lofts twist
  or waver otherwise, even where the sketches look perfect. Where the outline is smooth all round, guide rails join the corners
  that belong together.
- An outline is read halfway up its walls, where no rounded rim frays it, and sides that run into arcs are made tangent: Fusion
  rounds an edge like that in one go, and stops at every kink otherwise. A rim is rounded before anything is put on it.
- Letters and numbers are one sketch and one shallow cut.
- Fusion can fail without an error: a cut that finds "no target body", a wing section bent by its own dimensions, a chamfer that swallows
  half the part. The add-in checks the outline of every sketch and the volume after every rounded edge, and says so when a step did nothing.
- Radii are measured on the corners of the mesh, which lie on the true surface; its triangles cut across.
- Then the best of all of them is put together. Thousands of points are placed a hair inside and a hair outside the
  surface, and each asks only one question: is it in the part? To a step a designer could take (any outline seen at any
  height from any side, any step one of the other ways has found) that is a pattern of yes and no, and a history is a
  short list of such patterns, where the last one that touches a point decides. Which outline is best, and from where to
  where, follows from one sum for any place in the list. So hundreds of complete histories are tried in seconds, and
  a swept bar found by one way ends up beside the bosses and pockets found by another.
- Sketches of one part share their numbers: a height that is a flat face somewhere is used
  everywhere, and near-equal values snap to it.
- A file whose points are slightly off, saved on a coarse grid for example, is noticed, and its surfaces are then
  looked for with a looser tolerance.
- Fusion then builds it and the result is measured. If it is off or a fillet is refused,
  other orders are tried: equal fillets in one step, fillets that stop at their own edge,
  every block rounded as soon as it is made, the rims of openings before the edges around them,
  round bosses as cylinders of their own, round bites cut last. The next try is taken
  from the history that has come closest so far.
- A part with nearly every edge rounded is also tried without its roundings: a ball of the fillet's radius touches exactly
  the faces it joins, so every point of the fillet can be put back on the sharp edge. The fillets are found again by
  comparing the sharp body with the original mesh.
- Every edge the mesh shows rounded or bevelled must belong to a fillet or chamfer, and those that
  are named are measured along their length: overlooked ones are added, wrong sizes and types corrected.
- Walls of different features that lie in one plane are moved into exactly one plane, and each sketch is solved to the
  last digit before Fusion sees it. Otherwise cuts miss walls by a thousandth and leave hair-thin faces. Fusion counts
  such faces in every finished body, and a build without them wins.
- Every rounded edge carries several marker points, so an edge that another feature has cut
  in two is still found and checked along its whole length.

### Tests

Tests need [build123d](https://github.com/gumyr/build123d) in addition:

    python tests/unit.py
    python tests/make_parts.py
    python tests/unseen_parts.py
    python tests/feature_parts.py
    python tests/relief_parts.py
    python tests/run_tests.py

The first takes seconds and needs neither CAD nor Fusion. The next three make the test parts, at least one for every feature in
the table above. The last converts them,
rebuilds many of them in OpenCascade and compares those with the CAD model they came from. With Fusion open,
`python tests/run_in_fusion.py` builds all of them in Fusion and measures every body, and
`python tests/reopen.py file.f3d Base_height "14 mm"` reopens a result and edits a dimension.

To watch a part being built step by step in Fusion, put `{"step": 0.5, "hold": 5}` in `%USERPROFILE%\.stl2f3d\watch.json`: half a
second after each step, and five seconds at the end.

While you work on the code, `python install.py --dev` makes the add-in and the menu use this folder instead of the
installed copy.

## Where the ideas come from

Much of this has been thought about before. These helped; only ideas were taken, no code:

- **CADFit** (Nehme, Whalen, Ahmed, [arXiv 2605.01171](https://arxiv.org/abs/2605.01171)): going backwards over a finished history and dropping
  every step it can do without.
- **ICAD** (Garifullin et al., [arXiv 2611.37246](https://arxiv.org/abs/2611.37246)): moving the ends of finished steps to where the part has a face, and outlines
  with the fewest curves by dynamic programming.
- **ABRA-CAD** ([arXiv 2611.37420](https://arxiv.org/abs/2611.37420)): trying steps on sample points instead of solids, which makes it cheap to
  search for whole histories.
- **DeFillet** (Jiang et al., [SIGGRAPH 2025](https://xiaowuga.github.io/pub/DeFillet.html)): a fillet as the track of a rolling ball.
- Benkő, Kós, Várady, Andor and Martin, [*Constrained fitting in reverse engineering*](https://orca.cardiff.ac.uk/1812/1/ConstrainedFitting.pdf) (2002): sizes and directions a designer
  would have chosen.
- The belt profiles use the dimensions of the parametric timing pulley by droftarts (2012), as found in
  [pulley_customizable](https://github.com/Kekht/pulley_customizable).

The solid modelling outside Fusion is done by [Manifold](https://github.com/elalish/manifold).

The program was written with Claude Code. OpenAI's Codex wrote most of `tube_hull.py`, `slits.py` and `tiles.py` and parts of `curves.py`, and audited
all of it; searching a history backwards, over what still has to be explained, was its idea. Google's Gemini wrote part of `curves.py` and
audited it as well, looked up how experienced users build things in Fusion (the few points for lofted wing sections come from there), and
ChatGPT reviewed it.

## Not affiliated

This is an independent project. Autodesk and Fusion are trademarks of Autodesk, Inc., which has nothing to do with
it.
