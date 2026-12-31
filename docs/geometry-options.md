# Optional geometry and verification settings

Use the project Python environment from this checkout. The defaults keep the usual recognition search and CPU distance evaluator.

* Set STL2F3D_GRAPH=1 to try adjacency-based removal and replay on the first recognition pass. Closed solids with isolated simple, stepped or countersunk bores and four-wall cuts or bosses are candidates. The regular search remains available.
* Set STL2F3D_OPENCL=1 on Windows to run large candidate batches on a double-precision OpenCL GPU. Distance buffers are reused within each worker. Small batches, spatial indexing and solid modeling remain on CPU. The evaluator falls back to NumPy if OpenCL is missing or fails.
* In a Windows PowerShell session with the Python environment activated, run `.\limited.ps1 tests/unit.py` or `.\limited.ps1 -m stl2f3d --help`. The launcher selects half the available logical processors, up to four recognition workers and one BLAS thread per worker, and enables OpenCL. It restores the calling shell's settings afterward. It targets a single Windows processor group and cannot bound unrelated processes or an already running Fusion session.

The add-in needs both builder.py and drill.py from the same version. A failed native countersink or pointed blind hole uses a revolved cut. The fallback section is an editable sketch with explicit geometry. It does not recreate the native hole dialog.

For a plain through bore, grouping can reverse the drilling direction when the opposite exit is clear and the endpoints still agree. Blind, stepped and countersunk holes retain their entry side. Graph mode also checks for short secondary chamfers across the ends of larger bevels.

The fallback sketch uses a fixed starting point, shared coordinates and driving dimensions on axis-aligned section planes. An unsupported orientation is reported in loose_sketches. Section dimensions are independent of the native hole dialog.
