import numpy as np
import math

from shapely.geometry import LineString, MultiLineString, Polygon, MultiPolygon, GeometryCollection
from shapely.affinity import translate
from shapely.geometry.collection import GeometryCollection
from shapely.ops import unary_union, linemerge, nearest_points
from shapely.geometry import LineString
from shapely.strtree import STRtree
from shapely.errors import ShapelyError

from slicer import debug_print_polygons_with_holes

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection


def safe_buffer(geometry, distance, resolution=16, **kwargs):
    """
    Buffers geometry with automatic repair for invalid shapes.
    If geometry is invalid, attempts .buffer(0) to fix it first.
    Logs issues and returns the original or fixed geometry as fallback.
    """
    try:
        if geometry.is_empty:
            print("[INFO] Skipping buffer: geometry is empty.")
            return geometry

        if not geometry.is_valid:
            print(f"[WARNING] Geometry invalid before buffering. Attempting repair. Bounds: {geometry.bounds}")
            geometry = geometry.buffer(0)
            if not geometry.is_valid:
                print(f"[ERROR] Geometry still invalid after repair. Skipping buffer. Bounds: {geometry.bounds}")
                return geometry

        result = geometry.buffer(distance, resolution=resolution, **kwargs)
        if result.is_empty or not result.is_valid:
            print(f"[WARNING] Buffer result invalid or empty. Input bounds: {geometry.bounds}, Area: {geometry.area}")
        return result

    except ShapelyError as e:
        print(f"[SHAPELY ERROR] Buffer failed: {e}")
    except Exception as e:
        print(f"[ERROR] Unexpected error during buffer: {e}")

    print(f"[DEBUG] Returning unmodified geometry. Bounds: {geometry.bounds}, Area: {geometry.area}")
    return geometry


def debug_plot_polygons(polygons, title="Debug View", color='blue', alpha=0.2):
    """Visualize polygons with exterior in one color and holes in red."""
    if isinstance(polygons, Polygon):
        polygons = [polygons]
    elif isinstance(polygons, MultiPolygon):
        polygons = polygons.geoms
    elif isinstance(polygons, GeometryCollection):
        polygons = polygons.geoms

    fig, ax = plt.subplots()
    exterior_patches = []
    hole_patches = []

    for poly in polygons:
        if poly.is_empty or not poly.is_valid:
            continue

        # Exterior ring
        exterior_coords = [(x, y) for x, y, *_ in poly.exterior.coords]
        exterior = MplPolygon(exterior_coords, closed=True)
        exterior_patches.append(exterior)

        # Interior holes in red
        for interior in poly.interiors:
            hole_coords = [(x, y) for x, y, *_ in interior.coords]
            hole = MplPolygon(hole_coords, closed=True)
            hole_patches.append(hole)

    ax.add_collection(PatchCollection(exterior_patches, facecolor=color, edgecolor='black', alpha=alpha))
    ax.add_collection(PatchCollection(hole_patches, facecolor='red', edgecolor='black', alpha=0.5))

    ax.autoscale()
    ax.set_title(title)
    ax.set_aspect('equal')
    plt.show()


def generate_contour_paths(pockets, contours, external_contour, tool_diameter):
    """Generate contour toolpaths that handle overlapping contours via intersection, not merging."""
    if not contours or contours.is_empty:
        return []

    tool_radius = tool_diameter / 2
    conts = [c for c in contours.geoms] if isinstance(contours, MultiPolygon) else [contours]

    external_offset = safe_buffer(external_contour, tool_radius, join_style=1)

    # --- Step 2: Create all offset subregions from contours ---
    offset_paths = []
    for poly in conts:
        if not poly.is_valid or poly.is_empty:
            continue

        # Offset entire polygon (outer + holes)
        offset = poly.buffer(tool_radius, join_style=1)
        if offset.is_empty:
            continue

        # Extract outer shell
        ext = Polygon(offset.exterior)
        if not offset.exterior.is_empty and not ext.equals(Polygon(external_offset.exterior)):
            offset_paths.append(ext)

        # Extract each hole as a separate polygon
        for interior in offset.interiors:
            int = Polygon(interior)
            good_int = True
            for hole in external_offset.interiors:
                if int.equals(Polygon(hole)):
                    good_int = False
                    break
            if good_int:
                offset_paths.append(int)

    # --- Step 3: Process intersections and filter overlapping areas ---
    external_paths = safe_buffer(external_contour, tool_diameter/2, join_style=1)
    processed_paths = [Polygon(external_paths.exterior)]
    for interior in external_paths.interiors:
        processed_paths.append(Polygon(interior))
    used = set()
    n = len(offset_paths)

    for i, a in enumerate(offset_paths):
        if i in used:
            continue

        for j, b in enumerate(offset_paths):
            if j in used:
                continue

            if a.overlaps(b):
                diff = a.difference(b)
                if not diff.is_empty and diff.area > 0:
                    processed_paths.append(diff)
                    used.add(i)
                    used.add(j)

        if i not in used:
            if not a.is_empty and a.area > 0:
                processed_paths.append(a)
                used.add(i)

    # Step 4: Sanity-check & build clean input lists
    edge_lines = [LineString(p.exterior) for p in processed_paths]

    safe_edges = []
    safe_polygons = []

    for edge, poly in zip(edge_lines, processed_paths):
        is_safe = True

        for target in conts:
            # Defensive check
            if not hasattr(target, "boundary"):
                continue

            # Check for intersection or containment (edge fully inside target)
            if edge.intersects(target) or target.contains(edge):
                is_safe = False
                break

        if is_safe:
            safe_edges.append(edge)
            safe_polygons.append(poly)

    # Build pocketing regions from contours:
    # Step 1: Determine nesting level
    levels = {}
    for poly in safe_polygons:
        levels[poly] = 0
        for npoly in safe_polygons:
            collision = npoly.buffer(.5, join_style=1)

            if npoly == poly:
                continue
            if collision.covers(poly):
                levels[poly] += 1

    # Step 2: Group polygons by nesting level
    grouped = {}
    for poly, lvl in levels.items():
        if grouped.keys().__contains__(lvl):
            grouped[lvl].append(poly)
        else:
            grouped[lvl] = [poly]

    # Step 3: Subtract odd-level polygons from even-level ones
    max_level = max(grouped.keys())
    pocket_regions = []

    # Preprocess known holes from the external contour
    external_holes = []
    for interior in external_offset.interiors:
        hole_poly = Polygon(interior)
        if hole_poly.is_valid and not hole_poly.is_empty:
            external_holes.append(hole_poly)

    for level in range(0, max_level, 2):
        base = unary_union(grouped.get(level, []))
        holes = unary_union(grouped.get(level + 1, []))
        region = base.difference(holes) if not holes.is_empty else base

        # If result is empty, skip
        if region.is_empty:
            continue

        # Flatten to list of polygons
        if isinstance(region, Polygon):
            region_polys = [region]
        else:
            region_polys = list(region.geoms)

        # Remove any polygons that exactly match an external hole
        filtered_polys = []
        for poly in region_polys:
            if not any(poly.equals(hole) for hole in external_holes):
                filtered_polys.append(poly)

        # Union the filtered result back into one multipolygon (optional)
        if filtered_polys:
            cleaned_region = unary_union(filtered_polys)
            pocket_regions.append(cleaned_region)

    return safe_edges, unary_union(pocket_regions)


def generate_raster_fill_paths(pockets, contours, external_contour, tool_diameter, step_over=0.5):
    """Generate ordered raster fill paths while avoiding intersections with contours."""

    paths, polygons = generate_contour_paths(pockets, contours, external_contour, tool_diameter)
    if not polygons or polygons.is_empty:
        return paths

    tool_radius = tool_diameter/2

    spacing = tool_diameter * step_over
    all_segments = []

    polys = polygons.geoms if isinstance(polygons, MultiPolygon) else [polygons]
    contour_list = contours.geoms if isinstance(contours, MultiPolygon) else [contours]

    cleaned_pocket_list = []
    for poly in polys:
        clean = True
        for cont in contour_list:
            if poly.intersects(cont):
                clean = False
                break
        if clean:
            cleaned_pocket_list.append(poly)

    # --- Step 1: Build collision zones from all contours ---
    collision_zones = []
    for poly in contour_list:
        if poly.is_valid and not poly.is_empty:
            collision = poly.buffer(tool_diameter/2, join_style=1)
            collision_zones.append(collision)

    for interior in external_contour.buffer(tool_radius).interiors:
        collision_zones.append(Polygon(interior))

    collision_zone = unary_union(collision_zones)

    # --- Step 2: Generate raster segments ---
    for poly in cleaned_pocket_list:
        if not poly.is_valid or poly.is_empty:
            continue

        inset_poly = poly.buffer(-tool_radius*step_over, join_style=2)
        if inset_poly.is_empty or not inset_poly.is_valid:
            continue

        minx, miny, maxx, maxy = inset_poly.bounds
        horizontal = (maxx - minx) >= (maxy - miny)

        pos = miny if horizontal else minx
        end_pos = maxy if horizontal else maxx

        while pos <= end_pos:
            scanline = LineString(
                [(minx, pos), (maxx, pos)] if horizontal else [(pos, miny), (pos, maxy)]
            )
            clipped = scanline.intersection(inset_poly)

            if clipped.is_empty:
                pos += spacing
                continue

            segments = []
            if isinstance(clipped, LineString):
                segments = [clipped]
            elif isinstance(clipped, MultiLineString):
                segments = list(clipped.geoms)

            for seg in segments:
                if seg.length > 0:
                    all_segments.append(list(seg.coords))

            pos += spacing

    if not all_segments:
        return paths

    # --- Step 3: Chain segments with collision checks ---
    remaining = all_segments[:]

    while remaining:
        current = remaining.pop(0)
        ordered_coords = current[:]

        while remaining:
            last_point = ordered_coords[-1]

            min_dist = float('inf')
            best_index = None
            reversed_segment = False

            # --- Build STRtree from geometries ---
            remaining_lines = [LineString(seg) for seg in remaining]
            geom_to_index = {LineString(seg): i for i, seg in enumerate(remaining)}
            tree = STRtree(remaining_lines)

            for i, seg in enumerate(remaining):
                d_start = math.dist(last_point, seg[0])
                d_end = math.dist(last_point, seg[-1])

                candidate_start = LineString([last_point, seg[0]])
                candidate_end = LineString([last_point, seg[-1]])
                excluded = LineString(seg)

                # --- START point test ---
                if d_start < min_dist and d_start <= 2 * tool_diameter and not candidate_start.intersects(collision_zone):
                    # Make sure we don’t cross any *other* remaining segments
                    intersects_future = any(
                        candidate_start.crosses(other)
                        for other in remaining_lines
                        if not other.equals(excluded)
                    )
                    if not intersects_future:
                        min_dist = d_start
                        best_index = i
                        reversed_segment = False

                # --- END point test ---
                if d_end < min_dist and d_end <= 2 * tool_diameter and not candidate_end.intersects(collision_zone):
                    intersects_future = any(
                        candidate_end.crosses(other)
                        for other in remaining_lines
                        if not other.equals(excluded)
                    )
                    if not intersects_future:
                        min_dist = d_end
                        best_index = i
                        reversed_segment = True

            # --- Final segment link ---
            if best_index is not None:
                next_seg = remaining.pop(best_index)
                if reversed_segment:
                    next_seg.reverse()

                if ordered_coords[-1] == next_seg[0]:
                    ordered_coords.extend(next_seg[1:])
                else:
                    ordered_coords.extend(next_seg)
            else:
                break

        paths.append(LineString(ordered_coords))

    return paths


# def link_paths_with_rapids(tool_paths):
#     """Insert rapid moves (green) between tool paths."""
#
#     def flatten_point(pt):
#         """Ensure a point is a 2D (x, y) tuple."""
#         if isinstance(pt, (list, tuple)) and len(pt) >= 2:
#             return (float(pt[0]), float(pt[1]))
#         raise ValueError(f"Invalid point: {pt}")
#
#     result = []
#     last_end = None
#     for path in tool_paths:
#         coords = list(path.coords)
#         if len(coords) < 2:
#             continue  # Skip degenerate paths
#
#         try:
#             start_pt = flatten_point(coords[0])
#             end_pt = flatten_point(coords[-1])
#         except ValueError as e:
#             print(f"Skipping path due to malformed coords: {e}")
#             continue
#
#         if last_end and LineString([last_end, start_pt]).length > 1e-6:
#             try:
#                 result.append(("rapid", LineString([last_end, start_pt])))
#             except Exception as e:
#                 print(f"Failed to create rapid line: {e}")
#
#         result.append(("cut", path))
#         last_end = end_pt
#
#     return result

def link_paths_with_rapids(tool_paths):
    """Insert rapid moves between tool paths using nearest-neighbor optimization."""

    def flatten_point(pt):
        """Ensure a point is a 2D (x, y) tuple."""
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            return (float(pt[0]), float(pt[1]))
        raise ValueError(f"Invalid point: {pt}")

    def dist(a, b):
        """Euclidean distance between two points."""
        return math.hypot(b[0] - a[0], b[1] - a[1])

    # Filter out degenerate or malformed paths
    valid_paths = []
    for path in tool_paths:
        coords = list(path.coords)
        if len(coords) >= 2:
            try:
                start_pt = flatten_point(coords[0])
                end_pt = flatten_point(coords[-1])
                valid_paths.append((start_pt, end_pt, path))
            except ValueError:
                continue

    result = []
    visited = [False] * len(valid_paths)
    current_idx = 0
    visited[current_idx] = True
    _, last_end, current_path = valid_paths[current_idx]
    result.append(("cut", current_path))

    for _ in range(len(valid_paths) - 1):
        closest_idx = None
        closest_dist = float('inf')
        for i, (start_pt, _, _) in enumerate(valid_paths):
            if visited[i]:
                continue
            d = dist(last_end, start_pt)
            if d < closest_dist:
                closest_dist = d
                closest_idx = i

        if closest_idx is not None:
            start_pt, end_pt, next_path = valid_paths[closest_idx]
            if dist(last_end, start_pt) > 1e-6:
                result.append(("rapid", LineString([last_end, start_pt])))
            result.append(("cut", next_path))
            visited[closest_idx] = True
            last_end = end_pt

    return result


def generate_toolpaths(layer_dict, tool_diameter=0.25, step_over=0.5):
    """Top-level toolpath generator."""
    toolpaths_by_layer = {}

    for z, (contours, pockets) in layer_dict.items():
        # --- Step 1: Create global contour path ---
        all_regions = []
        conts = contours.geoms if isinstance(contours, MultiPolygon) else [contours]
        pocks = pockets.geoms if isinstance(pockets, MultiPolygon) else [pockets]
        for cont in conts:
            all_regions.append(cont)
        for pock in pocks:
            all_regions.append(pock)

        total_region = unary_union(all_regions)

        paths = generate_raster_fill_paths(pockets, contours, total_region, tool_diameter, step_over)

        labeled_paths = link_paths_with_rapids(paths)

        toolpaths_by_layer[z] = labeled_paths
    return toolpaths_by_layer
