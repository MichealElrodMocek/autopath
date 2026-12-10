import svgwrite
import os
from shapely.geometry import Polygon, MultiPolygon
from shapely.affinity import translate, scale

def export_layers(slices, filename, file_type = "SVG"):
    """ Save polygon layers as SVG files """
    def get_valid_polygons(geom):
        """ Flatten and filter to only valid polygon """
        if isinstance(geom, (Polygon, MultiPolygon)):
            return geom.geoms if isinstance(geom, MultiPolygon) else [geom]
        elif hasattr(geom, 'geoms'):
            return [g for g in geom.geoms if isinstance(g, Polygon)]
        return []

    def create_svg_canvas(polygons_list, filename, scale_factor=10):
        """ Create a canvas to draw gemoertry to """
        # Compute bounding box
        bounds = [poly.bounds for poly in polygons_list if not poly.is_empty]
        if not bounds:
            return
        minx = min(b[0] for b in bounds)
        miny = min(b[1] for b in bounds)
        maxx = max(b[2] for b in bounds)
        maxy = max(b[3] for b in bounds)

        width = (maxx - minx) * scale_factor
        height = (maxy - miny) * scale_factor
        dwg = svgwrite.Drawing(filename, size=(f"{width}px", f"{height}px"), viewBox=f"0 0 {width} {height}")

        def draw_polygon(poly, stroke="black", fill="black", opacity=1.0):
            translated = translate(poly, xoff=-minx, yoff=-miny)
            scaled = scale(translated, xfact=scale_factor, yfact=scale_factor, origin=(0, 0))

            def coords_to_svg_path(coords):
                return " ".join(f"{x:.3f},{height - y:.3f}" for x, y, *_ in coords)

            # Exterior path
            path_data = f"M {coords_to_svg_path(scaled.exterior.coords)} Z"
            # Holes as subpaths
            for hole in scaled.interiors:
                path_data += f" M {coords_to_svg_path(hole.coords)} Z"

            dwg.add(dwg.path(
                d=path_data,
                fill=fill,
                fill_opacity=opacity,
                stroke=stroke,
                stroke_width=1,
                fill_rule="evenodd"
            ))

        return dwg, draw_polygon

    if not slices:
        return

    # Sort Z heights and get the first non-empty layer for bounding box
    sorted_z = sorted(slices.keys())

    # Collect all valid polygons (contours + pockets) from all layers
    all_polys = []
    for z in sorted_z:
        contours, pockets = slices[z]

        all_polys.extend(get_valid_polygons(contours))
        all_polys.extend(get_valid_polygons(pockets))

    if not all_polys:
        return

    dwg, draw_polygon = create_svg_canvas(all_polys, filename)
    if not dwg:
        return

    total_slices = len(sorted_z)
    base_opacity = 1.0 / total_slices

    for i, z in enumerate(sorted_z):
        contours, pockets = slices[z]

        for g in get_valid_polygons(contours):
            if g and hasattr(g, "is_empty") and not g.is_empty:
                draw_polygon(g, stroke="black", fill="black", opacity=base_opacity)

        if pockets:
            for pocket in get_valid_polygons(pockets):
                if pocket and hasattr(pocket, "is_empty") and not pocket.is_empty:
                    draw_polygon(pocket, stroke="red", fill="red", opacity=base_opacity)

    dwg.save()

def export_gcode(toolpaths, filename="output.gcode",
                 safe_height=30,
                 feedrate=300,
                 plunge_rate=100,
                 rapid_rate=600,
                 spindle_speed=1000):
    """
    Export labeled toolpaths [(type, z, LineString)] to G-code.

    Parameters:
        toolpaths (list): List of tuples (type: 'cut' or 'rapid', z: float, path: LineString)
        filename (str): Output file path
        safe_height (float): Safe Z height for retraction
        feedrate (float): XY feed rate for cuts
        plunge_rate (float): Z-axis feed rate for plunging
        rapid_rate (float): Rapid XY move feed rate
        spindle_speed (int): Spindle RPM
    """
    with open(filename, "w") as f:
        f.write("(G-code Export)\n")
        f.write("G21 ; Set units to mm\n")
        f.write("G90 ; Absolute positioning\n")
        f.write(f"M3 S{spindle_speed} ; Spindle on\n")
        f.write("\n")

        prev_type = None
        for z, path in toolpaths.items():
            for p in path:
                tp_type, path = p
                coords = list(path.coords)
                if len(coords) < 2:
                    continue

                x0, y0 = coords[0]

                # --- Retract and move to start point ---
                if tp_type == "cut":
                    # 1. Retract
                    f.write(f"G0 Z{safe_height:.3f}\n")
                    # 2. Rapid to XY start point
                    f.write(f"G0 X{x0:.3f} Y{y0:.3f} F{rapid_rate:.1f}\n")
                    # 3. Plunge to cut depth
                    f.write(f"G1 Z{z:.3f} F{plunge_rate:.1f}\n")
                    # 4. Do the actual cut
                    for x, y in coords[1:]:
                        f.write(f"G1 X{x:.3f} Y{y:.3f} F{feedrate:.1f}\n")
                elif tp_type == "rapid":
                    f.write(f"G0 Z{safe_height:.3f}\n")  # ensure retract
                    f.write(f"G0 X{x0:.3f} Y{y0:.3f} F{rapid_rate:.1f}\n")  # move to start
                    for x, y in coords[1:]:
                        f.write(f"G0 X{x:.3f} Y{y:.3f} F{rapid_rate:.1f}\n")  # rapid move
                else:
                    print(f"Warning: unknown path type '{tp_type}', skipping.")
                    continue

            prev_type = tp_type

        f.write("\nM5 ; Spindle stop\n")
        f.write(f"G0 Z{safe_height:.3f} ; Final retract\n")
        f.write("G0 X0 Y0 ; Return to origin\n")
        f.write("M2 ; End of program\n")

    print(f"G-code written to '{os.path.abspath(filename)}'")
