# autopath

A toolpath generator for 3-axis CNC milling. autopath takes an STL model, slices it into layers, works out which material has to be removed at each depth, and writes 2.5D roughing toolpaths as G-code.

> **Status:** experimental. It has only been run against the sample meshes in this repo. Check every G-code file in a simulator before you run it on a machine.

## How it works

`Source/main.py` runs these steps:

1. **Slice.** The mesh is cut into horizontal cross-sections every `SLICE_STEP` mm, from the top of the part down (via [meshcut](https://pypi.org/project/meshcut/)).
2. **Contours.** Each layer's cross-section loops become polygons: outer boundaries with their holes. Each layer is merged with every layer above it, because a tool coming from above can't reach under an overhang.
3. **Pockets.** Material removed between one layer and the next becomes a pocket region, and pockets carry down to lower layers. Small holes inside a pocket (smaller than `MIN_HOLE_AREA`) are merged into the pocket so they get cleared with it.
4. **Toolpaths.** Part contours are offset by the tool radius. Pockets are filled with raster passes spaced at `tool diameter × step-over`, and the passes are chained together without cutting into the contours. Cuts are ordered nearest-neighbor first and joined with rapid moves.
5. **G-code.** The paths are written to `output.gcode`: millimeters, absolute positioning, a retract to the safe height before each cut, then plunge and cut.
6. **Viewer.** A Qt window opens. Use the slider to step through the layers and the checkboxes to show or hide contours, pockets, cuts and rapids. Scroll to zoom and drag to pan.

There is also a standalone viewer, `Source/stl_viewer.py`. It renders an STL with OpenGL and colors faces by type: flat up-facing, flat down-facing, vertical, 45° chamfers and pocket floors. It's an early experiment in feature detection and isn't connected to the toolpath pipeline yet.

## Project layout

| Path | Purpose |
| --- | --- |
| `Source/main.py` | Entry point: runs the pipeline and opens the layer viewer |
| `Source/slicer.py` | Mesh slicing, contour building and pocket detection |
| `Source/toolpath_generator.py` | Contour offsets, raster fill and rapid linking |
| `Source/exporter.py` | G-code export and SVG layer export |
| `Source/stl_viewer.py` | Standalone OpenGL STL viewer with face classification |
| `Meshes/` | Sample STL models used for testing |
| `output.gcode` | Example output from a previous run |

## Setup

This repo uses [Git LFS](https://git-lfs.com/) for `*.stl` and `*.gcode` files. Install Git LFS before you clone:

```sh
git lfs install
git clone https://github.com/MichealElrodMocek/autopath.git
cd autopath
```

If you cloned without LFS, the mesh files will be small text pointers. Run `git lfs pull` to download the real files.

Then install the Python dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run from the repository root, because the mesh path in `main.py` is relative to it:

```sh
python Source/main.py
```

This writes `output.gcode` to the current directory and opens the layer viewer.

To process a different model or change the cut, edit the constants at the top of `Source/main.py`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `STL_PATH` | `Meshes/CAM Testing V2.stl` | Model to process |
| `SLICE_STEP` | `1.1` | Depth of each layer, in mm |
| `TOOL_DIAMETER` | `3.175` | Flat end mill diameter, in mm (1/8") |
| `MIN_POCKET_AREA` | `0.5` | Holes smaller than this (mm²) are dropped from pocket regions |
| `MIN_HOLE_AREA` | `300` | Holes inside a pocket smaller than this (mm²) are cleared with the pocket |

The step-over (`0.4`) is passed to `generate_toolpaths()` in `main()`. Feed rates, plunge rate, spindle speed and safe height are arguments of `export_gcode()` in `Source/exporter.py`. The defaults are 300 mm/min feed, 100 mm/min plunge, 1000 RPM and a 30 mm safe height.

To run the STL viewer on its own:

```sh
python Source/stl_viewer.py
```

Then use **File → Open STL**.

## Limitations

- **Work zero must match the model's origin.** Z depths in the G-code come straight from the STL's coordinates.
- The output is 2.5D roughing with a flat end mill only. Sloped faces such as chamfers and fillets come out as steps the height of `SLICE_STEP`.
- There is no command-line interface yet. Settings are constants in the source.

## License

GPL-3.0. See [LICENSE](LICENSE).
