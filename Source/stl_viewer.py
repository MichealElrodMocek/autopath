import sys
import numpy as np
import ctypes
import random
import os
import traceback

from stl import mesh
from collections import defaultdict
from PyQt5.QtWidgets import QApplication, QFileDialog, QMainWindow, QAction, QOpenGLWidget, QMessageBox
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QSlider, QVBoxLayout, QWidget, QLabel
from PyQt5.QtCore import Qt

from OpenGL.GL import *
from OpenGL.GLU import *


class STLViewer(QOpenGLWidget):
    def __init__(self, parent=None):
        super(STLViewer, self).__init__(parent)
        self.mesh = None
        self.vbo = None
        self.vertex_count = 0
        self.bounding_box = None

        self.display_bounding_box = False
        self.show_lighting = True
        self.show_mesh = True
        self.show_chamfers = True

        self.rot_x = 0
        self.rot_y = 0
        self.zoom = -200
        self.last_pos = None

        self.chamfer_groups = []
        self.pocket_groups = []
        self.face_group_map = {}
        self.group_colors = {}
        self.group_id = None

    def load_stl(self, file_path, tool_radius=0.5):
        # --- Reset persistent state ---
        self.chamfer_groups.clear()
        self.pocket_groups.clear()
        self.face_group_map.clear()
        self.group_colors.clear()
        self.group_id = None
        self.vertex_data = None
        self.vertex_count = 0
        self.bounding_box = None

        self.mesh = mesh.Mesh.from_file(file_path)
        vertices = self.mesh.vectors.reshape(-1, 3)

        # --- Center mesh at origin ---
        center = np.mean(vertices, axis=0)
        vertices -= center
        self.mesh.vectors -= center.reshape((1, 1, 3))

        normals = np.repeat(self.mesh.normals, 3, axis=0)
        colors = np.full((len(vertices), 3), [0.8, 0.8, 0.8], dtype=np.float32)

        face_normals = self.mesh.normals
        vertical_faces = []
        upward_flat_faces = []
        downward_flat_faces = []
        positive_chamfer_faces = []
        negative_chamfer_faces = []
        three_d_faces = []

        # --- Classify by angle and Z orientation ---
        for i, normal in enumerate(face_normals):
            norm = np.linalg.norm(normal)
            if norm == 0:
                continue
            normal = normal / norm
            angle = np.degrees(np.arccos(np.clip(abs(normal[2]), -1, 1)))

            if angle < 1.0:
                if normal[2] > 0:
                    upward_flat_faces.append(i)
                    colors[i * 3:i * 3 + 3] = [0.6, 0.3, 0.7]  # Purple/Brown
                else:
                    downward_flat_faces.append(i)
                    colors[i * 3:i * 3 + 3] = [1.0, 0.4, 0.4]  # Red
            elif 89 < angle < 91:
                vertical_faces.append(i)
                colors[i * 3:i * 3 + 3] = [0.6, 0.6, 0.6]  # Gray
            elif 44 < angle < 46:
                if normal[2] > 0:
                    positive_chamfer_faces.append(i)
                else:
                    negative_chamfer_faces.append(i)

        # --- Build adjacency and neighbors ---
        adjacency = defaultdict(set)
        for i, tri in enumerate(self.mesh.vectors):
            edges = [tuple(sorted((tuple(tri[j]), tuple(tri[(j + 1) % 3])))) for j in range(3)]
            for edge in edges:
                adjacency[edge].add(i)

        neighbors = defaultdict(set)
        for edge, faces in adjacency.items():
            for f in faces:
                neighbors[f].update(faces - {f})

        def triangle_area(v0, v1, v2):
            return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))

        def group_faces(seed_faces, check_vertical=True, check_flat=True, min_area=0.5):
            visited = set()
            groups = []
            for i in seed_faces:
                if i in visited:
                    continue
                group = set()
                stack = [i]
                touches_vertical = not check_vertical
                touches_flat = not check_flat
                total_area = 0.0
                while stack:
                    f = stack.pop()
                    if f in visited:
                        continue
                    visited.add(f)
                    group.add(f)
                    tri = self.mesh.vectors[f]
                    total_area += triangle_area(tri[0], tri[1], tri[2])
                    if check_vertical and any(n in vertical_faces for n in neighbors[f]):
                        touches_vertical = True
                    if check_flat and any(n in upward_flat_faces for n in neighbors[f]):
                        touches_flat = True
                    stack.extend(n for n in neighbors[f] if n in seed_faces and n not in visited)
                if touches_vertical and touches_flat and total_area >= min_area:
                    groups.append(group)
            return groups

        # --- Classify chamfers ---
        pos_chamfers = group_faces(positive_chamfer_faces)
        neg_chamfers = group_faces(negative_chamfer_faces, min_area=tool_radius * tool_radius * np.pi)

        # --- Classify pockets ---
        chamfer_faces = set().union(*pos_chamfers, *neg_chamfers)
        pocket_faces = set(upward_flat_faces) - chamfer_faces
        visited = set()
        pocket_groups = []
        min_pocket_area = 50  # Adjust this threshold as needed
        for i in pocket_faces:
            if i in visited:
                continue
            group = set()
            stack = [i]
            total_area = 0.0
            while stack:
                f = stack.pop()
                if f in visited:
                    continue
                visited.add(f)
                group.add(f)
                tri = self.mesh.vectors[f]
                total_area += triangle_area(tri[0], tri[1], tri[2])
                stack.extend(n for n in neighbors[f] if n in pocket_faces and n not in visited)
            if total_area >= min_pocket_area:
                pocket_groups.append(group)
            else:
                print(f"Rejected pocket group: area={total_area:.4f}")

        # --- Assign colors and record group data ---
        group_id = 0
        for group in pos_chamfers:
            color = [0.3, 1.0, 1.0]  # Cyan (positive chamfer)
            self.chamfer_groups.append(group)
            self.group_colors[group_id] = color
            for f in group:
                self.face_group_map[f] = group_id
                colors[f * 3:f * 3 + 3] = color
            group_id += 1

        for group in neg_chamfers:
            color = [1.0, 0.6, 0.2]  # Orange (negative chamfer)
            self.chamfer_groups.append(group)
            self.group_colors[group_id] = color
            for f in group:
                self.face_group_map[f] = group_id
                colors[f * 3:f * 3 + 3] = color
            group_id += 1

        for group in pocket_groups:
            color = [0.6, 0.9, 0.6]  # Light green
            self.pocket_groups.append(group)
            self.group_colors[group_id] = color
            for f in group:
                self.face_group_map[f] = group_id
                colors[f * 3:f * 3 + 3] = color
            group_id += 1

        # --- Classify remaining 3D faces not in any group ---
        all_faces = set(range(len(self.mesh.vectors)))
        used_faces = set(self.face_group_map.keys())
        vertical_set = set(vertical_faces)
        remaining_faces = all_faces - used_faces - vertical_set

        visited = set()
        for i in remaining_faces:
            if i in visited:
                continue

            group = set()
            stack = [i]
            total_area = 0.0
            initial_normal = self.mesh.normals[i]
            initial_z_sign = np.sign(initial_normal[2])  # +1, -1, or 0
            down_facing = initial_z_sign < -0.1

            while stack:
                f = stack.pop()
                if f in visited:
                    continue
                visited.add(f)

                normal = self.mesh.normals[f]
                if np.sign(normal[2]) != initial_z_sign:
                    continue  # Skip face if it flips direction

                group.add(f)
                tri = self.mesh.vectors[f]
                total_area += triangle_area(tri[0], tri[1], tri[2])

                stack.extend(n for n in neighbors[f]
                             if n in remaining_faces and n not in visited)

            if group:
                color = [1.0, 0.2, 0.7] if down_facing else [0.7, 0.7, 0.2]
                self.group_colors[group_id] = color
                for f in group:
                    self.face_group_map[f] = group_id
                    colors[f * 3:f * 3 + 3] = color
                group_id += 1


        # --- Final Vertex Buffer ---
        self.vertex_data = np.hstack((normals, colors, vertices)).astype(np.float32)
        self.vertex_count = len(vertices)

        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
        self.vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, self.vertex_data.nbytes, self.vertex_data, GL_STATIC_DRAW)

        # --- Bounding Box ---
        min_corner = np.min(vertices, axis=0)
        max_corner = np.max(vertices, axis=0)
        self.bounding_box = (min_corner, max_corner)

        self.update()

    def initializeGL(self):
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)
        glClearColor(0.1, 0.1, 0.1, 1.0)

    def resizeGL(self, w, h):
        glViewport(0, 0, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, w / h if h else 1.0, 1.0, 1000.0)
        glMatrixMode(GL_MODELVIEW)

    def draw_bounding_box(self):
        if not self.bounding_box:
            return
        min_corner, max_corner = self.bounding_box
        glColor3f(1.0, 0.0, 0.0)
        glBegin(GL_LINES)
        for x in [min_corner[0], max_corner[0]]:
            for y in [min_corner[1], max_corner[1]]:
                for z in [min_corner[2], max_corner[2]]:
                    for dx, dy, dz in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
                        nx, ny, nz = x + dx * (max_corner[0] - min_corner[0]), \
                                     y + dy * (max_corner[1] - min_corner[1]), \
                                     z + dz * (max_corner[2] - min_corner[2])
                        if min_corner[0] <= nx <= max_corner[0] and \
                           min_corner[1] <= ny <= max_corner[1] and \
                           min_corner[2] <= nz <= max_corner[2]:
                            glVertex3f(x, y, z)
                            glVertex3f(nx, ny, nz)
        glEnd()

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, self.zoom)
        glRotatef(self.rot_x, 1.0, 0.0, 0.0)
        glRotatef(self.rot_y, 0.0, 0.0, 1.0)

        # Draw the mesh
        if self.show_mesh and self.vbo:
            glEnableClientState(GL_NORMAL_ARRAY)
            glEnableClientState(GL_COLOR_ARRAY)
            glEnableClientState(GL_VERTEX_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, self.vbo)

            stride = 9 * 4  # 9 floats (3 normal, 3 color, 3 vertex) * 4 bytes each
            glNormalPointer(GL_FLOAT, stride, ctypes.c_void_p(0))
            glColorPointer(3, GL_FLOAT, stride, ctypes.c_void_p(12))
            glVertexPointer(3, GL_FLOAT, stride, ctypes.c_void_p(24))

            if self.show_lighting:
                glEnable(GL_LIGHTING)
            else:
                glDisable(GL_LIGHTING)

            glDrawArrays(GL_TRIANGLES, 0, self.vertex_count)
            glDisableClientState(GL_VERTEX_ARRAY)
            glDisableClientState(GL_COLOR_ARRAY)
            glDisableClientState(GL_NORMAL_ARRAY)

        # Draw bounding box if enabled
        if self.display_bounding_box:
            self.draw_bounding_box()

    def mousePressEvent(self, event):
        self.last_pos = event.pos()
        if event.button() == Qt.LeftButton:
            face_index = self.pick_face(event.x(), event.y())
            if face_index is not None and face_index in self.face_group_map:
                if self.group_id is not None:
                    default_color = [0.6, 0.9, 0.6]  # Default color (light green)
                    self.group_colors[self.group_id] = default_color

                    # Update colors in buffer
                    for f, g in self.face_group_map.items():
                        if g == self.group_id:
                            for i in range(3):
                                vertex_idx = f * 3 + i
                                self.vertex_data[vertex_idx, 3:6] = default_color

                self.group_id = self.face_group_map[face_index]

                highlight_color = [1.0, 0.0, 0.0]  # Red

                # Update colors in buffer
                for f, g in self.face_group_map.items():
                    if g == self.group_id:
                        for i in range(3):
                            vertex_idx = f * 3 + i
                            self.vertex_data[vertex_idx, 3:6] = highlight_color

                # Re-upload color buffer
                glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
                glBufferData(GL_ARRAY_BUFFER, self.vertex_data.nbytes, self.vertex_data, GL_STATIC_DRAW)
                self.update()

    def mouseMoveEvent(self, event):
        dx = event.x() - self.last_pos.x()
        dy = event.y() - self.last_pos.y()
        if event.buttons() & Qt.MiddleButton:
            self.rot_x += dy
            self.rot_y += dx
        self.last_pos = event.pos()
        self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        self.zoom += delta * 0.1
        self.update()

    def pick_face(self, x, y):
        self.makeCurrent()
        glFlush()
        glFinish()

        w, h = self.width(), self.height()

        # Read depth at mouse position
        pixel = glReadPixels(x, h - y, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT)
        if pixel is None:
            return None

        depth = pixel[0]
        if depth == 1.0:
            return None  # No geometry under cursor

        # Get 3D world coordinates from screen space
        modelview = glGetDoublev(GL_MODELVIEW_MATRIX)
        projection = glGetDoublev(GL_PROJECTION_MATRIX)
        viewport = glGetIntegerv(GL_VIEWPORT)

        win_x = x
        win_y = viewport[3] - y
        win_z = depth

        world_coords = gluUnProject(win_x, win_y, win_z, modelview, projection, viewport)
        click_point = np.array(world_coords[:3])

        # Find closest face by center point
        min_dist = float('inf')
        closest_face = None
        for i, tri in enumerate(self.mesh.vectors):
            center = np.mean(tri, axis=0)
            dist = np.linalg.norm(center - click_point)
            if dist < min_dist:
                min_dist = dist
                closest_face = i

        return closest_face


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.viewer = STLViewer()
        self.setCentralWidget(self.viewer)
        self.init_menu()
        self.setWindowTitle("GPU Accelerated STL Viewer")
        self.resize(1000, 800)

    def init_menu(self):
        open_action = QAction('Open STL', self)
        open_action.triggered.connect(self.open_stl_file)

        # Bounding Box Toggle
        self.toggle_box_action = QAction('Toggle Bounding Box', self, checkable=True)
        self.toggle_box_action.setChecked(self.viewer.display_bounding_box)  # Initial state
        self.toggle_box_action.triggered.connect(self.toggle_bounding_box)

        # Lighting Toggle
        self.toggle_lighting_action = QAction('Toggle Lighting', self, checkable=True)
        self.toggle_lighting_action.setChecked(self.viewer.show_lighting)  # Initial state
        self.toggle_lighting_action.triggered.connect(self.toggle_lighting)

        # Mesh Visibility Toggle
        self.toggle_mesh_action = QAction('Toggle Mesh Visibility', self, checkable=True)
        self.toggle_mesh_action.setChecked(self.viewer.show_mesh)
        self.toggle_mesh_action.triggered.connect(self.toggle_mesh_visibility)

        # Chamfer Toggle
        self.toggle_chamfers_action = QAction('Toggle Chamfers', self, checkable=True)
        self.toggle_chamfers_action.setChecked(self.viewer.show_chamfers)
        self.toggle_chamfers_action.triggered.connect(self.toggle_chamfers)

        menubar = self.menuBar()
        file_menu = menubar.addMenu('File')
        file_menu.addAction(open_action)

        view_menu = menubar.addMenu('View')
        view_menu.addAction(self.toggle_box_action)
        view_menu.addAction(self.toggle_lighting_action)
        view_menu.addAction(self.toggle_mesh_action)
        view_menu.addAction(self.toggle_chamfers_action)


    def open_stl_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open STL File", "", "STL Files (*.stl)")
        if file_path:
            self.viewer.load_stl(file_path)

    def toggle_bounding_box(self):
        self.viewer.display_bounding_box = not self.viewer.display_bounding_box
        self.toggle_box_action.setChecked(self.viewer.display_bounding_box)  # Update checkmark
        self.viewer.update()

    def toggle_lighting(self):
        self.viewer.show_lighting = not self.viewer.show_lighting
        self.toggle_lighting_action.setChecked(self.viewer.show_lighting)  # Update checkmark
        self.viewer.update()

    def toggle_mesh_visibility(self):
        self.viewer.show_mesh = not self.viewer.show_mesh
        self.toggle_mesh_action.setChecked(self.viewer.show_mesh)  # Already had this
        self.viewer.update()

    def toggle_chamfers(self):
        self.viewer.show_chamfers = not self.viewer.show_chamfers
        self.toggle_chamfers_action.setChecked(self.viewer.show_chamfers)  # Already had this
        self.viewer.update()


def excepthook(exc_type, exc_value, exc_traceback):
    """Catches all exceptions, including Qt C++ crashes."""
    error_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    print("CRITICAL ERROR:", error_msg)
    with open("../crash_log.txt", "a") as f:
        f.write(error_msg)
    QMessageBox.critical(None, "Fatal Error", str(exc_value))


if __name__ == '__main__':

    sys.excepthook = excepthook

    os.environ["QT_OPENGL"] = "desktop"
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
