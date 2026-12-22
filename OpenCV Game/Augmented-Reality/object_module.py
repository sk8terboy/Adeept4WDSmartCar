# some functions for creation and rendering of 3d objects were borrowed/inspired from 
# Juan Gallostra Acín's repository - https://github.com/juangallostra/augmented-reality 

'''
Copyright (c) 2018 Juan Gallostra Acín

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'''

#contains code to the .obj file and augment the object

import cv2
import numpy as np
from pathlib import Path


GROUND_PLANE_COLOR = (0, 0, 0)


def _clip_polygon_near_plane(points, near_depth):
    clipped = []
    previous = points[-1]
    previous_inside = previous[2] >= near_depth
    for current in points:
        current_inside = current[2] >= near_depth
        if current_inside != previous_inside:
            fraction = (near_depth - previous[2]) / (current[2] - previous[2])
            intersection = previous + fraction * (current - previous)
            intersection[2] = near_depth
            clipped.append(intersection)
        if current_inside:
            clipped.append(current)
        previous = current
        previous_inside = current_inside
    return np.asarray(clipped, dtype=np.float64)


def _clip_polygon_to_frame(points, width, height):
    clipped = [point for point in points]
    boundaries = (
        (0, 0, True),
        (0, width - 1, False),
        (1, 0, True),
        (1, height - 1, False),
    )
    for axis, boundary, keep_greater in boundaries:
        if not clipped:
            break
        output = []
        previous = clipped[-1]
        previous_inside = (
            previous[axis] >= boundary
            if keep_greater
            else previous[axis] <= boundary
        )
        for current in clipped:
            current_inside = (
                current[axis] >= boundary
                if keep_greater
                else current[axis] <= boundary
            )
            if current_inside != previous_inside:
                fraction = (boundary - previous[axis]) / (
                    current[axis] - previous[axis]
                )
                intersection = previous + fraction * (current - previous)
                output.append(intersection)
            if current_inside:
                output.append(current)
            previous = current
            previous_inside = current_inside
        clipped = output
    return np.asarray(clipped, dtype=np.float64)


def _draw_projected_polygon(img, points, color):
    height, width = img.shape[:2]
    if (
        len(points) < 3
        or not np.isfinite(points).all()
        or points[:, 0].max() < 0
        or points[:, 1].max() < 0
        or points[:, 0].min() >= width
        or points[:, 1].min() >= height
    ):
        return
    if (
        points[:, 0].min() < 0
        or points[:, 1].min() < 0
        or points[:, 0].max() >= width
        or points[:, 1].max() >= height
    ):
        points = _clip_polygon_to_frame(points, width, height)
    if len(points) < 3:
        return
    pixels = np.rint(points).astype(np.int32)
    if abs(cv2.contourArea(pixels)) >= 1:
        cv2.fillConvexPoly(img, pixels, color)


def augment(img, obj, projection, template, scale = 4):
    h, w = template.shape
    img = np.ascontiguousarray(img, dtype=np.uint8)

    marker_corners = np.array(
        [[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]],
        dtype=np.float64,
    )
    marker_homogeneous = (
        marker_corners @ projection[:, :3].T + projection[:, 3]
    )
    marker_center = np.array([w / 2, h / 2, 0], dtype=np.float64)
    marker_depth = marker_center @ projection[2, :3] + projection[2, 3]
    if marker_depth <= 0 or not np.isfinite(marker_depth):
        return img
    near_depth = max(marker_depth * 0.02, 1e-3)
    marker_polygon = _clip_polygon_near_plane(marker_homogeneous, near_depth)
    if len(marker_polygon) >= 3:
        marker_pixels = marker_polygon[:, :2] / marker_polygon[:, 2, np.newaxis]
        marker_pixels = _clip_polygon_to_frame(
            marker_pixels,
            img.shape[1],
            img.shape[0],
        )
        if len(marker_pixels) >= 3:
            cv2.fillConvexPoly(
                img,
                np.rint(marker_pixels).astype(np.int32),
                (0, 0, 0),
            )

    vertices = np.asarray(obj.vertices, dtype=np.float32) * scale
    points = vertices[:, [2, 0, 1]]
    points[:, 0] += w / 2
    points[:, 1] += h / 2
    homogeneous_vertices = (
        points @ projection[:, :3].T + projection[:, 3]
    )

    frame_height, frame_width = img.shape[:2]
    if obj.render_face_vertices is not None:
        face_homogeneous = homogeneous_vertices[obj.render_face_vertices]
        face_vertex_depths = face_homogeneous[:, :, 2]
        face_depths = face_vertex_depths.mean(axis=1)
        front_faces = np.all(face_vertex_depths >= near_depth, axis=1)
        crossing_faces = (
            np.any(face_vertex_depths < near_depth, axis=1)
            & np.any(face_vertex_depths >= near_depth, axis=1)
        )
        safe_projected_vertices = np.full(
            (len(homogeneous_vertices), 2),
            np.nan,
            dtype=np.float64,
        )
        safe_vertices = homogeneous_vertices[:, 2] >= near_depth
        safe_projected_vertices[safe_vertices] = (
            homogeneous_vertices[safe_vertices, :2]
            / homogeneous_vertices[safe_vertices, 2, np.newaxis]
        )
        projected_faces = safe_projected_vertices[obj.render_face_vertices]
        face_colors = obj.render_face_colors
        all_face_homogeneous = face_homogeneous
        if getattr(obj, "ground_plane", None) is not None:
            ground_points = np.asarray(obj.ground_plane, dtype=np.float32) * scale
            ground_points = ground_points[:, [2, 0, 1]]
            ground_points[:, 0] += w / 2
            ground_points[:, 1] += h / 2
            homogeneous_ground = (
                ground_points @ projection[:, :3].T + projection[:, 3]
            )
            ground_triangles = np.array([[0, 1, 2], [0, 2, 3]])
            ground_homogeneous_faces = homogeneous_ground[ground_triangles]
            all_face_homogeneous = np.concatenate(
                (all_face_homogeneous, ground_homogeneous_faces),
                axis=0,
            )
            ground_vertex_depths = ground_homogeneous_faces[:, :, 2]
            face_depths = np.concatenate(
                (face_depths, ground_vertex_depths.mean(axis=1)),
            )
            front_faces = np.concatenate(
                (front_faces, np.all(ground_vertex_depths >= near_depth, axis=1))
            )
            crossing_faces = np.concatenate(
                (
                    crossing_faces,
                    np.any(ground_vertex_depths < near_depth, axis=1)
                    & np.any(ground_vertex_depths >= near_depth, axis=1),
                )
            )
            projected_ground = np.full(
                (len(homogeneous_ground), 2),
                np.nan,
                dtype=np.float64,
            )
            safe_ground = homogeneous_ground[:, 2] >= near_depth
            projected_ground[safe_ground] = (
                homogeneous_ground[safe_ground, :2]
                / homogeneous_ground[safe_ground, 2, np.newaxis]
            )
            projected_faces = np.concatenate(
                (projected_faces, projected_ground[ground_triangles]),
                axis=0,
            )
            face_colors = face_colors + [GROUND_PLANE_COLOR, GROUND_PLANE_COLOR]

        x, y = projected_faces[:, :, 0], projected_faces[:, :, 1]
        area = np.abs(
            np.sum(x * np.roll(y, 1, axis=1) - y * np.roll(x, 1, axis=1), axis=1)
        ) / 2
        inside_frame = (
            (x.min(axis=1) >= 0)
            & (y.min(axis=1) >= 0)
            & (x.max(axis=1) < frame_width)
            & (y.max(axis=1) < frame_height)
        )
        visible_faces = (
            front_faces
            & np.isfinite(projected_faces).all(axis=(1, 2))
            & (area >= 1)
            & (x.max(axis=1) >= 0)
            & (y.max(axis=1) >= 0)
            & (x.min(axis=1) < frame_width)
            & (y.min(axis=1) < frame_height)
        )
        draw_order = np.flatnonzero(visible_faces)
        draw_order = draw_order[
            np.argsort(face_depths[draw_order], kind="stable")[::-1]
        ]
        for face_index in draw_order:
            face_points = projected_faces[face_index]
            if inside_frame[face_index]:
                pixels = np.rint(face_points).astype(np.int32)
                if cv2.contourArea(pixels) >= 1:
                    cv2.fillConvexPoly(img, pixels, face_colors[face_index])
            else:
                _draw_projected_polygon(
                    img,
                    face_points,
                    face_colors[face_index],
                )

        clipped_faces = []
        for face_index in np.flatnonzero(crossing_faces):
            clipped = _clip_polygon_near_plane(
                all_face_homogeneous[face_index],
                near_depth,
            )
            if len(clipped) < 3:
                continue
            clipped_pixels = clipped[:, :2] / clipped[:, 2, np.newaxis]
            clipped_faces.append(
                (
                    float(clipped[:, 2].mean()),
                    clipped_pixels,
                    face_colors[face_index],
                )
            )
        for _, clipped_pixels, color in sorted(
            clipped_faces,
            key=lambda face: face[0],
            reverse=True,
        ):
            _draw_projected_polygon(img, clipped_pixels, color)
    else:
        face_depths = [
            homogeneous_vertices[face_vertices, 2].mean()
            for face_vertices, _ in obj.render_faces
        ]
        draw_order = np.argsort(face_depths)[::-1]
        for face_index in draw_order:
            face_vertices, color = obj.render_faces[face_index]
            face_homogeneous = homogeneous_vertices[face_vertices]
            clipped = _clip_polygon_near_plane(face_homogeneous, near_depth)
            if len(clipped) < 3:
                continue
            face_points = clipped[:, :2] / clipped[:, 2, np.newaxis]
            _draw_projected_polygon(img, face_points, color)
        
    return img

class three_d_object:
    DEFAULT_COLOR = (192, 192, 192)

    def __init__(self, filename_obj, filename_texture=None, color_fixed=False):
        obj_path = Path(filename_obj)
        self.texture = None
        if filename_texture is not None:
            self.texture = cv2.imread(str(filename_texture))
            if self.texture is None:
                raise FileNotFoundError(f"Could not load texture: {filename_texture}")

        self.vertices = []
        self.faces = []
        self.texcoords = []
        self.materials = {}

        with obj_path.open("r", encoding="utf-8", errors="replace") as obj_file:
            obj_lines = obj_file.readlines()

        for line in obj_lines:
            values = line.split()
            if values and values[0] == "mtllib":
                for library_name in values[1:]:
                    self._load_material_library(obj_path.parent / library_name)

        active_material = None
        for line in obj_lines:
            if line.startswith("#"):
                continue

            values = line.split()
            if not values:
                continue

            if values[0] == "v":
                self.vertices.append([float(value) for value in values[1:4]])
            elif values[0] == "vt":
                self.texcoords.append([float(value) for value in values[1:3]])
            elif values[0] == "usemtl" and len(values) > 1:
                active_material = values[1]
            elif values[0] == "f":
                face_vertices = []
                face_texcoords = []
                for vertex in values[1:]:
                    indices = vertex.split("/")
                    face_vertices.append(int(indices[0]))
                    if len(indices) > 1 and indices[1]:
                        face_texcoords.append(int(indices[1]))
                    else:
                        face_texcoords.append(0)
                self.faces.append(
                    [face_vertices, face_texcoords, active_material]
                )

        for face in self.faces:
            material = self.materials.get(face[2])
            if material is not None:
                color = material["color"]
                if material["texture"] is not None and all(face[1]):
                    color = self.decide_face_color(
                        face[1],
                        material["texture"],
                        self.texcoords,
                    )
            elif self.texture is not None and all(face[1]):
                color = self.decide_face_color(
                    face[1],
                    self.texture,
                    self.texcoords,
                )
            else:
                color = self.DEFAULT_COLOR
            face[2] = color

        self.render_faces = [
            (np.asarray(face[0], dtype=np.int32) - 1, face[2])
            for face in self.faces
        ]
        if self.render_faces and all(len(indices) == 3 for indices, _ in self.render_faces):
            self.render_face_vertices = np.stack(
                [indices for indices, _ in self.render_faces]
            )
            self.render_face_colors = [
                color for _, color in self.render_faces
            ]
        else:
            self.render_face_vertices = None
            self.render_face_colors = []

    def _load_material_library(self, library_path):
        if not library_path.is_file():
            print(f"Material library not found: {library_path}")
            return

        current_material = None
        with library_path.open("r", encoding="utf-8", errors="replace") as material_file:
            for line in material_file:
                values = line.split()
                if not values or values[0].startswith("#"):
                    continue

                if values[0] == "newmtl" and len(values) > 1:
                    current_material = values[1]
                    self.materials[current_material] = {
                        "color": self.DEFAULT_COLOR,
                        "texture": None,
                    }
                elif current_material is not None and values[0] == "Kd":
                    rgb = [float(value) for value in values[1:4]]
                    if len(rgb) == 3:
                        self.materials[current_material]["color"] = tuple(
                            round(max(0.0, min(channel, 1.0)) * 255)
                            for channel in reversed(rgb)
                        )
                elif current_material is not None and values[0] == "map_Kd":
                    texture_name = line.split(maxsplit=1)[1].strip()
                    texture_path = library_path.parent / texture_name
                    texture = cv2.imread(str(texture_path))
                    if texture is None:
                        print(
                            f"Diffuse texture for {current_material} not found: "
                            f"{texture_path}"
                        )
                    else:
                        self.materials[current_material]["texture"] = texture

    @staticmethod
    def decide_face_color(texture_indices, texture, texcoords):
        height, width = texture.shape[:2]
        coordinates = [
            texcoords[index - 1 if index > 0 else len(texcoords) + index]
            for index in texture_indices
            if index != 0
        ]
        if not coordinates:
            return three_d_object.DEFAULT_COLOR

        u = round(
            sum(coordinate[0] for coordinate in coordinates) / len(coordinates)
            * width
        )
        v = round(
            (
                1
                - sum(coordinate[1] for coordinate in coordinates) / len(coordinates)
            )
            * height
        )
        u = max(0, min(u, width - 1))
        v = max(0, min(v, height - 1))
        return tuple(int(channel) for channel in texture[v, u])