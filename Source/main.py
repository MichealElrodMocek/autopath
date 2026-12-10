import os
import sys
import numpy as np
import traceback

from stl import Mesh
from slicer import slice_mesh, generate_geometry
from toolpath_generator import generate_toolpaths
from exporter import export_layers, export_gcode

from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QSlider, QLabel, QCheckBox, QHBoxLayout, QMessageBox
from PyQt5.QtGui import QPainter, QColor, QPen, QPainterPath
from shapely.geometry import MultiPolygon, Polygon
from PyQt5.QtCore import Qt, QPointF


# --- Configuration ---
SCALE_FACTOR = 10
OVERLAY_MODE = True
INDIVIDUAL_MODE = True

SLICE_STEP = 1.1
MIN_POCKET_AREA = 0.5
MIN_HOLE_AREA = 300
TOOL_DIAMETER = 3.175

STL_PATH = os.path.join("Meshes","CAM Testing V2.stl")
#STL_PATH = os.path.join("Meshes","Nema17-2020-1.1.stl")


class LayerViewer(QWidget):
    def __init__(self, layers, toolpaths, scale_factor=100):
        super().__init__()
        self.layers = dict(sorted(layers.items()))
        self.toolpaths = toolpaths
        self.z_keys = list(self.layers.keys())
        self.num_layers = len(self.z_keys)
        self.current_index = self.num_layers - 1
        self.base_scale = scale_factor
        self.zoom = 1.0
        self.offset = [0, 0]
        self.last_mouse_pos = None

        # UI
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(self.num_layers - 1)
        self.slider.setValue(self.current_index)
        self.slider.valueChanged.connect(self.update_layer)

        self.label = QLabel()
        self.update_layer(self.current_index)

        self.chk_contours = QCheckBox("Contours")
        self.chk_contours.setChecked(True)
        self.chk_pockets = QCheckBox("Pockets")
        self.chk_pockets.setChecked(True)
        self.chk_cuts = QCheckBox("Cuts")
        self.chk_cuts.setChecked(True)
        self.chk_rapids = QCheckBox("Rapids")
        self.chk_rapids.setChecked(True)

        self.chk_contours.stateChanged.connect(self.update)
        self.chk_pockets.stateChanged.connect(self.update)
        self.chk_cuts.stateChanged.connect(self.update)
        self.chk_rapids.stateChanged.connect(self.update)


        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.slider)

        toggles = QHBoxLayout()
        toggles.addWidget(self.chk_contours)
        toggles.addWidget(self.chk_pockets)
        toggles.addWidget(self.chk_cuts)
        toggles.addWidget(self.chk_rapids)

        layout.addLayout(toggles)

        self.setLayout(layout)
        self.setWindowTitle("Layer Toolpath Viewer")
        self.resize(1000, 1000)

    def update_layer(self, index):
        self.current_index = index
        z = self.z_keys[index]
        self.label.setText(f"Layer {index + 1}/{self.num_layers} @ Z = {z:.4f}")
        self.update()

    def paintEvent(self, event):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)

        transform = qp.transform()
        transform.translate(self.offset[0], self.offset[1])
        transform.scale(self.zoom * self.base_scale, -self.zoom * self.base_scale)
        qp.setTransform(transform)

        z = self.z_keys[self.current_index]
        contours, pockets = self.layers[z]

        if self.chk_contours.isChecked():
            self.draw_shapes(qp, contours, QColor(0, 0, 0), 1.0)
        if self.chk_pockets.isChecked():
            self.draw_shapes(qp, pockets, QColor(255, 0, 0), 1.0)
        if self.chk_cuts.isChecked():
            self.draw_toolpaths(qp, self.toolpaths.get(z, []), "cut", QColor(0, 0, 255))
        if self.chk_rapids.isChecked():
            self.draw_toolpaths(qp, self.toolpaths.get(z, []), "rapid",  QColor(0, 200, 0))

    def draw_shapes(self, qp, geom, color, opacity):
        if not geom or geom.is_empty:
            return
        polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
        for poly in polys:
            if poly.is_empty:
                continue
            path = self.polygon_to_path(poly)
            fill_color = QColor(color)
            fill_color.setAlphaF(opacity)
            qp.setBrush(fill_color)
            pen = QPen(color)
            pen.setWidthF(1.0 / (self.zoom * self.base_scale))
            qp.setPen(pen)
            qp.drawPath(path)

    def draw_toolpaths(self, qp, paths, toolpath_type, color):
        for typ, line in paths:
            if typ != toolpath_type:
                continue
            pen = QPen(color)
            pen.setWidthF(1.5 / (self.zoom * self.base_scale))
            qp.setPen(pen)

            coords = list(line.coords)
            for i in range(len(coords) - 1):
                p1 = QPointF(float(coords[i][0]), float(coords[i][1]))
                p2 = QPointF(float(coords[i + 1][0]), float(coords[i + 1][1]))
                qp.drawLine(p1, p2)

    def polygon_to_path(self, poly):
        path = QPainterPath()

        def add_ring(coords):
            coords = [(x, y) for x, y, *_ in coords]
            path.moveTo(*coords[0])
            for pt in coords[1:]:
                path.lineTo(*pt)
            path.closeSubpath()

        add_ring(poly.exterior.coords)
        for interior in poly.interiors:
            add_ring(interior.coords)
        return path

    def wheelEvent(self, event):
        # Mouse position in widget (pixel) coordinates
        mouse_pos = event.pos()

        # Convert to world coordinates before zoom
        x = (mouse_pos.x() - self.offset[0]) / (self.zoom * self.base_scale)
        y = -(mouse_pos.y() - self.offset[1]) / (self.zoom * self.base_scale)  # y is flipped

        # Zoom in or out
        delta = event.angleDelta().y()
        zoom_factor = 1.25 if delta > 0 else 0.8
        new_zoom = self.zoom * zoom_factor

        # Update the offset to keep the world point under cursor stationary
        self.offset[0] = mouse_pos.x() - x * (new_zoom * self.base_scale)
        self.offset[1] = mouse_pos.y() + y * (new_zoom * self.base_scale)  # flip y back

        self.zoom = new_zoom
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.last_mouse_pos = event.pos()

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos:
            dx = event.pos().x() - self.last_mouse_pos.x()
            dy = event.pos().y() - self.last_mouse_pos.y()
            self.offset[0] += dx
            self.offset[1] += dy
            self.last_mouse_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.last_mouse_pos = None

def excepthook(exc_type, exc_value, exc_traceback):
    """Catches all exceptions, including Qt C++ crashes."""
    error_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    print("CRITICAL ERROR:", error_msg)
    with open("../crash_log.txt", "a") as f:
        f.write(error_msg)
    QMessageBox.critical(None, "Fatal Error", str(exc_value))

def main():
    m = Mesh.from_file(STL_PATH)
    slices = slice_mesh(m, SLICE_STEP)
    geometry = generate_geometry(slices, MIN_POCKET_AREA, MIN_HOLE_AREA)
    toolpaths = generate_toolpaths(geometry, tool_diameter=TOOL_DIAMETER, step_over=0.4)

    export_gcode(toolpaths)

    sys.excepthook = excepthook
    app = QApplication(sys.argv)
    viewer = LayerViewer(geometry, toolpaths)
    viewer.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
