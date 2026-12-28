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


def _rasterize_face_index(rendered_face_ids, face_index, points=None, pixels=None):
    if pixels is None:
        clipped_points = _clip_polygon_to_frame(
            points,
            rendered_face_ids.shape[1],
            rendered_face_ids.shape[0],
        )
        if len(clipped_points) < 3:
            return
        pixels = np.rint(clipped_points).astype(np.int32)

    if abs(cv2.contourArea(pixels)) >= 1:
        cv2.fillConvexPoly(rendered_face_ids, pixels, int(face_index))


def _rasterize_depth_buffer(projected_faces, vertex_depths, face_indices, width, height):
    depth_buffer = np.full((height, width), np.inf, dtype=np.float64)
    rendered_face_ids = np.full((height, width), -1, dtype=np.int32)

    for face_index in face_indices:
        points = projected_faces[face_index]
        if not np.isfinite(points).all():
            continue
        clipped_points = _clip_polygon_to_frame(points, width, height)
        if len(clipped_points) < 3:
            continue
        polygon = np.rint(clipped_points).astype(np.int32)
        left, top, region_width, region_height = cv2.boundingRect(polygon)
        if region_width <= 0 or region_height <= 0:
            continue
        mask = np.zeros((region_height, region_width), dtype=np.uint8)
        polygon[:, 0] -= left
        polygon[:, 1] -= top
        cv2.fillConvexPoly(mask, polygon, 1)
        sample_y, sample_x = np.nonzero(mask)
        if not len(sample_x):
            continue
        sample_x = sample_x + left
        sample_y = sample_y + top

        x0, y0 = points[0]
        x1, y1 = points[1]
        x2, y2 = points[2]
        determinant = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(determinant) < 1e-8:
            continue
        lambda_0 = (
            (y1 - y2) * sample_x
            + (x2 - x1) * sample_y
            + x1 * y2
            - x2 * y1
        ) / determinant
        lambda_1 = (
            (y2 - y0) * sample_x
            + (x0 - x2) * sample_y
            + x2 * y0
            - x0 * y2
        ) / determinant
        reciprocal_depth = (
            lambda_0 / vertex_depths[face_index, 0]
            + lambda_1 / vertex_depths[face_index, 1]
            + (1 - lambda_0 - lambda_1) / vertex_depths[face_index, 2]
        )
        valid = np.isfinite(reciprocal_depth) & (reciprocal_depth > 0)
        sample_x = sample_x[valid]
        sample_y = sample_y[valid]
        candidate_depth = 1 / reciprocal_depth[valid]
        closer = candidate_depth < depth_buffer[sample_y, sample_x]
        sample_x = sample_x[closer]
        sample_y = sample_y[closer]
        depth_buffer[sample_y, sample_x] = candidate_depth[closer]
        rendered_face_ids[sample_y, sample_x] = face_index

    return rendered_face_ids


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

    texture_background = (
        img.copy()
        if getattr(obj, "use_texture_mapping", False)
        else None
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
        model_face_count = len(face_homogeneous)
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
        texture_mapping_enabled = getattr(obj, "use_texture_mapping", False)
        face_textures = getattr(obj, "render_face_textures", ())
        face_uvs = getattr(obj, "render_face_uvs", None)
        unique_textures = []
        rendered_face_ids = None
        texture_indices_by_identity = {}
        if texture_mapping_enabled and face_textures and face_uvs is not None:
            for texture in face_textures:
                if texture is not None and id(texture) not in texture_indices_by_identity:
                    texture_indices_by_identity[id(texture)] = len(unique_textures)
                    unique_textures.append(texture)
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
        signed_area = (
            np.sum(x * np.roll(y, 1, axis=1) - y * np.roll(x, 1, axis=1), axis=1)
        ) / 2
        area = np.abs(signed_area)
        camera_facing_faces = signed_area > 0
        camera_facing_faces[model_face_count:] = True
        inside_frame = (
            (x.min(axis=1) >= 0)
            & (y.min(axis=1) >= 0)
            & (x.max(axis=1) < frame_width)
            & (y.max(axis=1) < frame_height)
        )
        visible_faces = (
            front_faces
            & camera_facing_faces
            & np.isfinite(projected_faces).all(axis=(1, 2))
            & (area >= 1)
            & (x.max(axis=1) >= 0)
            & (y.max(axis=1) >= 0)
            & (x.min(axis=1) < frame_width)
            & (y.min(axis=1) < frame_height)
        )
        face_texture_indices = np.full(model_face_count, -1, dtype=np.int16)
        if unique_textures:
            valid_texture_faces = (
                front_faces[:model_face_count]
                & (area[:model_face_count] >= 1)
                & np.isfinite(face_uvs).all(axis=(1, 2))
            )
            for texture in unique_textures:
                material_faces = np.fromiter(
                    (face_texture is texture for face_texture in face_textures),
                    dtype=bool,
                    count=model_face_count,
                )
                face_texture_indices[
                    valid_texture_faces & material_faces
                ] = texture_indices_by_identity[id(texture)]
            if np.any(face_texture_indices >= 0):
                rendered_face_ids = np.full(
                    (frame_height, frame_width),
                    -1,
                    dtype=np.int32,
                )
        draw_order = np.flatnonzero(visible_faces)
        draw_order = draw_order[
            np.argsort(face_depths[draw_order], kind="stable")[::-1]
        ]
        inside_indices = draw_order[inside_frame[draw_order]]
        inside_pixels = np.rint(projected_faces[inside_indices]).astype(np.int32)
        pixel_coordinates = inside_pixels.astype(np.float64)
        pixel_x, pixel_y = pixel_coordinates[:, :, 0], pixel_coordinates[:, :, 1]
        pixel_areas = np.abs(
            np.sum(
                pixel_x * np.roll(pixel_y, 1, axis=1)
                - pixel_y * np.roll(pixel_x, 1, axis=1),
                axis=1,
            )
        ) / 2
        pixels_by_face = np.zeros(
            (len(projected_faces), 3, 2),
            dtype=np.int32,
        )
        pixels_by_face[inside_indices] = inside_pixels
        drawable_inside = np.zeros(len(projected_faces), dtype=bool)
        drawable_inside[inside_indices] = pixel_areas >= 1
        if rendered_face_ids is not None:
            rendered_face_ids = _rasterize_depth_buffer(
                projected_faces,
                all_face_homogeneous[:, :, 2],
                np.flatnonzero(visible_faces),
                frame_width,
                frame_height,
            )
            covered_pixels = rendered_face_ids >= 0
            face_color_array = np.asarray(face_colors, dtype=np.uint8)
            img[covered_pixels] = face_color_array[
                rendered_face_ids[covered_pixels]
            ]
            draw_order = ()
        for face_index in draw_order:
            face_points = projected_faces[face_index]
            if (
                rendered_face_ids is not None
                and face_index < model_face_count
                and face_texture_indices[face_index] >= 0
            ):
                if inside_frame[face_index]:
                    if drawable_inside[face_index]:
                        _rasterize_face_index(
                            rendered_face_ids,
                            face_index,
                            pixels=pixels_by_face[face_index],
                        )
                else:
                    _rasterize_face_index(
                        rendered_face_ids,
                        face_index,
                        points=face_points,
                    )
                continue
            if inside_frame[face_index]:
                if drawable_inside[face_index]:
                    cv2.fillConvexPoly(
                        img,
                        pixels_by_face[face_index],
                        face_colors[face_index],
                    )
                    if rendered_face_ids is not None:
                        _rasterize_face_index(
                            rendered_face_ids,
                            face_index,
                            pixels=pixels_by_face[face_index],
                        )
            else:
                _draw_projected_polygon(
                    img,
                    face_points,
                    face_colors[face_index],
                )
                if rendered_face_ids is not None:
                    _rasterize_face_index(
                        rendered_face_ids,
                        face_index,
                        points=face_points,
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
                    face_index,
                )
            )
        for _, clipped_pixels, color, face_index in sorted(
            clipped_faces,
            key=lambda face: face[0],
            reverse=True,
        ):
            if rendered_face_ids is not None:
                continue
            _draw_projected_polygon(img, clipped_pixels, color)

        if rendered_face_ids is not None:
            winning_texture_ids = np.full(
                (frame_height, frame_width),
                -1,
                dtype=np.int16,
            )
            covered_pixels = rendered_face_ids >= 0
            face_texture_lookup = np.full(
                len(face_colors),
                -1,
                dtype=np.int16,
            )
            face_texture_lookup[:model_face_count] = face_texture_indices
            winning_texture_ids[covered_pixels] = face_texture_lookup[
                rendered_face_ids[covered_pixels]
            ]
            mapped_pixels = cv2.findNonZero(
                (winning_texture_ids >= 0).astype(np.uint8)
            )
            if mapped_pixels is not None:
                roi_x, roi_y, roi_width, roi_height = cv2.boundingRect(
                    mapped_pixels
                )
                texture_ids_region = winning_texture_ids[
                    roi_y : roi_y + roi_height,
                    roi_x : roi_x + roi_width,
                ]
                sample_y, sample_x = np.nonzero(texture_ids_region >= 0)
                sample_face_indices = rendered_face_ids[
                    sample_y + roi_y,
                    sample_x + roi_x,
                ]
                points = projected_faces[sample_face_indices]
                x0, y0 = points[:, 0, 0], points[:, 0, 1]
                x1, y1 = points[:, 1, 0], points[:, 1, 1]
                x2, y2 = points[:, 2, 0], points[:, 2, 1]
                sample_screen_x = sample_x + roi_x
                sample_screen_y = sample_y + roi_y
                determinant = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
                lambda_0 = (
                    (y1 - y2) * sample_screen_x
                    + (x2 - x1) * sample_screen_y
                    + x1 * y2
                    - x2 * y1
                ) / determinant
                lambda_1 = (
                    (y2 - y0) * sample_screen_x
                    + (x0 - x2) * sample_screen_y
                    + x2 * y0
                    - x0 * y2
                ) / determinant
                barycentric = np.column_stack(
                    (lambda_0, lambda_1, 1 - lambda_0 - lambda_1)
                )
                perspective_weights = (
                    barycentric / face_vertex_depths[sample_face_indices]
                )
                reciprocal_depth = perspective_weights.sum(axis=1)
                uv = np.sum(
                    perspective_weights[:, :, np.newaxis]
                    * face_uvs[sample_face_indices],
                    axis=1,
                ) / reciprocal_depth[:, np.newaxis]
                texture_map_x = np.zeros(
                    (roi_height, roi_width),
                    dtype=np.float32,
                )
                texture_map_y = np.zeros(
                    (roi_height, roi_width),
                    dtype=np.float32,
                )
                pixel_texture_ids = texture_ids_region[sample_y, sample_x]
                for texture_index, texture in enumerate(unique_textures):
                    selected = pixel_texture_ids == texture_index
                    if not np.any(selected):
                        continue
                    texture_height, texture_width = texture.shape[:2]
                    texture_map_x[sample_y[selected], sample_x[selected]] = (
                        np.clip(
                            uv[selected, 0] * (texture_width - 1),
                            0,
                            texture_width - 1,
                        )
                    )
                    texture_map_y[sample_y[selected], sample_x[selected]] = (
                        np.clip(
                            (1 - uv[selected, 1]) * (texture_height - 1),
                            0,
                            texture_height - 1,
                        )
                    )
                    texture_mask = texture_ids_region == texture_index
                    texture_region = cv2.remap(
                        texture,
                        texture_map_x,
                        texture_map_y,
                        cv2.INTER_LINEAR,
                    )
                    image_region = img[
                        roi_y : roi_y + roi_height,
                        roi_x : roi_x + roi_width,
                    ]
                    if texture_region.ndim == 3 and texture_region.shape[2] == 4:
                        source_pixels = texture_region[texture_mask]
                        background_region = texture_background[
                            roi_y : roi_y + roi_height,
                            roi_x : roi_x + roi_width,
                        ]
                        target_pixels = background_region[texture_mask]
                        alpha = source_pixels[:, 3:4].astype(np.float32) / 255
                        image_region[texture_mask] = np.rint(
                            source_pixels[:, :3] * alpha
                            + target_pixels * (1 - alpha)
                        ).astype(np.uint8)
                    else:
                        image_region[texture_mask] = texture_region[texture_mask]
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
        self.render_face_textures = []
        self.render_face_uvs = None

        if obj_path.suffix.lower() == ".fbx":
            self._load_fbx(obj_path)
            return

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

        face_textures = []
        face_uv_coordinates = []
        for face in self.faces:
            material = self.materials.get(face[2])
            if material is not None:
                color = material["color"]
                texture = material["texture"]
                if material["texture"] is not None and all(face[1]):
                    color = self.decide_face_color(
                        face[1],
                        material["texture"],
                        self.texcoords,
                    )
            elif self.texture is not None:
                texture = self.texture
                if all(face[1]):
                    color = self.decide_face_color(
                        face[1],
                        self.texture,
                        self.texcoords,
                    )
                else:
                    color = self.DEFAULT_COLOR
            else:
                color = self.DEFAULT_COLOR
                texture = None

            uv_coordinates = np.full(
                (len(face[0]), 2),
                np.nan,
                dtype=np.float32,
            )
            if texture is not None and all(face[1]):
                coordinate_indices = [
                    index - 1 if index > 0 else len(self.texcoords) + index
                    for index in face[1]
                ]
                uv_coordinates = np.asarray(
                    [self.texcoords[index] for index in coordinate_indices],
                    dtype=np.float32,
                )
            face[2] = color
            face_textures.append(texture)
            face_uv_coordinates.append(uv_coordinates)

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
            self.render_face_textures = face_textures
            self.render_face_uvs = np.stack(face_uv_coordinates)
        else:
            self.render_face_vertices = None
            self.render_face_colors = []
            self.render_face_textures = []
            self.render_face_uvs = None

    def _load_fbx(self, fbx_path):
        try:
            import assimp_py
        except ImportError as error:
            raise ImportError(
                "FBX support requires Python 3.9+ and assimp-py; "
                "install the AR requirements in this interpreter."
            ) from error

        scene = assimp_py.import_file(
            str(fbx_path),
            assimp_py.Process_Triangulate
            | assimp_py.Process_PreTransformVertices,
        )
        texture_cache = {}
        face_vertices = []
        face_colors = []
        face_textures = []
        face_uvs = []

        def load_diffuse_texture(texture_reference):
            if not texture_reference:
                return self.texture
            if isinstance(texture_reference, (list, tuple)):
                if not texture_reference:
                    return self.texture
                texture_reference = texture_reference[0]

            texture_name = str(texture_reference)
            if texture_name.startswith("*"):
                print(
                    f"Embedded FBX texture is not exposed by assimp-py: "
                    f"{texture_name}"
                )
                return self.texture

            texture_path = Path(texture_name.replace("\\", "/"))
            candidates = []
            if texture_path.is_absolute():
                candidates.append(texture_path)
            else:
                candidates.append(fbx_path.parent / texture_path)
            candidates.append(fbx_path.parent / texture_path.name)

            for candidate in candidates:
                if not candidate.is_file():
                    continue
                cache_key = str(candidate.resolve())
                if cache_key in texture_cache:
                    return texture_cache[cache_key]
                texture = cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)
                if texture is None:
                    continue
                if (
                    candidate.name == "ChatGPT Image Jul 27, 2026, 11_07_38 AM (2).png"
                    and texture.ndim == 3
                    and texture.shape[2] == 4
                ):
                    solid_alpha = (texture[:, :, 3] >= 128).astype(np.uint8)
                    supported_alpha = cv2.dilate(
                        solid_alpha,
                        np.ones((3, 3), dtype=np.uint8),
                    ) > 0
                    texture[~supported_alpha, 3] = 0
                if texture.ndim == 2:
                    texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
                texture_cache[cache_key] = texture
                return texture

            print(f"FBX diffuse texture not found: {texture_name}")
            return self.texture

        for mesh in scene.meshes:
            mesh_vertices = np.frombuffer(
                mesh.vertices,
                dtype=np.float32,
            ).reshape(-1, 3)
            vertex_offset = len(self.vertices)
            self.vertices.extend(mesh_vertices.tolist())

            material = scene.materials[mesh.material_index]
            diffuse_color = material.get("COLOR_DIFFUSE")
            if diffuse_color is not None and len(diffuse_color) >= 3:
                color = tuple(
                    round(max(0.0, min(float(channel), 1.0)) * 255)
                    for channel in reversed(diffuse_color[:3])
                )
            else:
                color = self.DEFAULT_COLOR
            diffuse_textures = material.get("TEXTURES", {}).get(
                assimp_py.TextureType_DIFFUSE
            )
            texture = load_diffuse_texture(diffuse_textures)
            self.materials[mesh.material_index] = {
                "color": color,
                "texture": texture,
            }

            if (
                mesh.texcoords
                and mesh.num_uv_components
                and mesh.num_uv_components[0] >= 2
            ):
                uv_components = mesh.num_uv_components[0]
                mesh_uvs = np.frombuffer(
                    mesh.texcoords[0],
                    dtype=np.float32,
                ).reshape(-1, uv_components)[:, :2]
            else:
                mesh_uvs = None

            mesh_indices = np.frombuffer(mesh.indices, dtype=np.uint32)
            if mesh_indices.size % 3:
                raise ValueError(
                    f"Assimp returned non-triangulated faces for {fbx_path}"
                )
            triangles = mesh_indices.reshape(-1, 3)
            for triangle in triangles:
                face_vertices.append(triangle.astype(np.int32) + vertex_offset)
                face_colors.append(color)
                face_textures.append(texture)
                if mesh_uvs is not None:
                    face_uvs.append(mesh_uvs[triangle].copy())
                else:
                    face_uvs.append(
                        np.full((3, 2), np.nan, dtype=np.float32)
                    )

        if not face_vertices:
            raise ValueError(f"FBX contains no renderable triangles: {fbx_path}")

        self.render_face_vertices = np.stack(face_vertices)
        self.render_face_colors = face_colors
        self.render_face_textures = face_textures
        self.render_face_uvs = np.stack(face_uvs)
        self.render_faces = list(zip(self.render_face_vertices, face_colors))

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