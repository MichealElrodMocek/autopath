import numpy as np
import meshcut
from shapely.geometry import Polygon, MultiPolygon, GeometryCollection, LineString, MultiLineString
from shapely.validation import make_valid, explain_validity
from shapely.ops import unary_union


def debug_print_polygons_with_holes(geometry, label="Geometry"):
    if geometry.is_empty:
        print(f"{label} is empty.")
        return

    if isinstance(geometry, Polygon):
        polygons = [geometry]
    elif isinstance(geometry, MultiPolygon):
        polygons = list(geometry.geoms)
    else:
        print(f"{label} is not Polygon or MultiPolygon. Type: {type(geometry)}")
        return

    print(f"{label} contains {len(polygons)} polygons.")
    for i, poly in enumerate(polygons):
        print(f" Polygon #{i}: area={poly.area:.5f}, holes={len(poly.interiors)}")
        for j, hole in enumerate(poly.interiors):
            hole_poly = Polygon(hole)
            print(f"  Hole #{j}: area={hole_poly.area:.5f}, coords sample={list(hole.coords)[:3]} ...")
        print("---")


def clean_polygon_holes(geometry, min_hole_area=0.05):
    """Removes small interior holes from polygons and makes geometry valid."""
    if geometry.is_empty:
        return geometry

    def safe_make_valid(geom):
        try:
            return make_valid(geom)  # Shapely 2.0+
        except Exception:
            return geom.buffer(0)    # Fallback for older versions

    def strip_small_holes(poly):
        if not isinstance(poly, Polygon):
            return poly
        new_holes = [
            hole for hole in poly.interiors
            if Polygon(hole).area >= min_hole_area
        ]
        fixed = Polygon(poly.exterior.coords, new_holes)
        return safe_make_valid(fixed)

    if isinstance(geometry, Polygon):
        return strip_small_holes(safe_make_valid(geometry))
    elif isinstance(geometry, MultiPolygon):
        cleaned = [strip_small_holes(safe_make_valid(p)) for p in geometry.geoms]
        return MultiPolygon(cleaned)
    elif isinstance(geometry, GeometryCollection):
        cleaned = [strip_small_holes(safe_make_valid(g)) for g in geometry.geoms if isinstance(g, Polygon)]
        return MultiPolygon(cleaned)

    return safe_make_valid(geometry)


def slice_mesh(mesh, slice_step, z_offset=1e-6):
    triangles = mesh.vectors  # shape (n_tri, 3, 3)
    # Flatten to vertex list and remove duplicates
    all_vertices = triangles.reshape(-1, 3)

    vertices, inverse_indices = np.unique(all_vertices, axis=0, return_inverse=True)
    faces = inverse_indices.reshape(-1, 3)

    z_min = np.min(vertices[:, 2])
    z_max = np.max(vertices[:, 2]) - slice_step
    z_heights = np.round(np.arange(z_max, z_min - z_offset, -slice_step), 200)  # Consistently rounded Z slices

    z_slices = {}
    plane_normal = [0, 0, 1]

    for z in z_heights:
        plane_origin = [0, 0, round(z, 4)]
        z_slices[round(z, 4)] = meshcut.cross_section(vertices, faces, plane_origin, plane_normal)

    return z_slices


def generate_contours(z_slices, min_pocket_area=0.05):
    contours_by_z = {}
    previous_layer = None

    for z, slice in z_slices.items():
        z = round(z, 4)
        contours = slice
        if not contours:
            continue

        polys = []
        used = set()

        # First pass: calculate containment depth for each contour
        depths = []
        for i, contour in enumerate(contours):
            poly = Polygon(contour)
            if not poly.is_valid:
                continue

            depth = 0
            for j, other in enumerate(contours):
                if i == j:
                    continue
                if Polygon(other).contains(poly):
                    depth += 1
            depths.append((i, depth))

        # Second pass: build polygons
        for i, depth in depths:
            if i in used:
                continue

            poly = Polygon(contours[i])

            # Outer polygon (even depth)
            if depth % 2 == 0:
                # Find its immediate holes (depth + 1)
                holes = []
                for j, (j_idx, j_depth) in enumerate(depths):
                    if j_depth == depth + 1 and j_idx not in used:
                        hole_poly = Polygon(contours[j_idx])
                        if poly.contains(hole_poly):
                            holes.append(hole_poly.exterior.coords)
                            used.add(j_idx)

                polys.append(Polygon(poly.exterior.coords, holes))
                used.add(i)

            # Islands (even depth > 0) get added as separate polys
            elif depth > 0 and depth % 2 == 0:
                polys.append(poly)
                used.add(i)

        current_layer = MultiPolygon(polys)

        if previous_layer:
            if not current_layer.is_valid:
                print(f"Invalid geometry at layer {z}:", explain_validity(current_layer))
                current_layer = current_layer.buffer(0)
            if not previous_layer.is_valid:
                print(f"Invalid geometry at layer above {z}:", explain_validity(previous_layer))
                previous_layer = previous_layer.buffer(0)

            current_layer = current_layer.union(previous_layer)

        previous_layer = make_valid(current_layer).buffer(0)
        contours_by_z[z] = previous_layer

    return contours_by_z


def generate_pockets(slices, min_pocket_area=0.05, min_hole_area=5):
    pockets = None
    pockets_by_z = {}
    previous_layer = None
    z_keys = sorted(slices.keys())
    for z in z_keys:
        current_layer = slices.get(round(z, 4))

        if previous_layer:
            raw_pockets = clean_polygon_holes(previous_layer.difference(current_layer), min_pocket_area)

            if raw_pockets:
                if pockets:
                    pockets = raw_pockets.union(pockets)
                else:
                    pockets = raw_pockets

                # Normalize to lists
                pocket_geoms = pockets.geoms if hasattr(pockets, 'geoms') else [pockets]
                layer_geoms = current_layer.geoms if hasattr(current_layer, 'geoms') else [current_layer]

                # Handle holes in current layer that might be pockets
                for poly in (previous_layer.geoms if hasattr(previous_layer, 'geoms') else [previous_layer]):
                    for interior in poly.interiors:
                        hole_2d = Polygon([(x, y) for x, y, *_ in interior.coords])

                        for pocket in pocket_geoms:
                            pocket_2d = Polygon([(x, y) for x, y, *_ in pocket.exterior.coords])

                            if pocket_2d.contains(hole_2d):
                                nested_inside_other = False

                                for region in layer_geoms:
                                    region_2d = Polygon([(x, y) for x, y, *_ in region.exterior.coords])
                                    if region_2d != pocket_2d and region_2d.contains(hole_2d):
                                        nested_inside_other = True
                                        break

                                if not nested_inside_other and hole_2d.area < min_hole_area:
                                    pockets = unary_union([pockets, hole_2d])
                                break

            if pockets is not None:
                pockets = clean_polygon_holes(pockets, .05)
                pockets_by_z[z] = pockets

        previous_layer = current_layer

    return pockets_by_z


def generate_geometry(slices, min_pocket_area = 0.05, min_hole_area = 5):
    # --- Step 1: Generate contoura data ---
    contours_by_z = generate_contours(slices)

    # --- Step 2: Back-propagate pockets ---
    pockets_by_z = generate_pockets(contours_by_z, min_pocket_area, min_hole_area)

    # --- Step 3: Combine to form layers --
    layers = {z: [contours_by_z.get(z), pockets_by_z.get(z)] for z in contours_by_z}

    return layers