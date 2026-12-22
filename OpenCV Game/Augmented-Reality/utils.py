import numpy as np

def get_extended_RT(A, H):
    homography_in_camera_space = np.linalg.solve(
        np.asarray(A, dtype=np.float64),
        np.asarray(H, dtype=np.float64),
    )
    r1 = homography_in_camera_space[:, 0]
    r2 = homography_in_camera_space[:, 1]
    translation = homography_in_camera_space[:, 2]

    scale = np.sqrt(np.linalg.norm(r1) * np.linalg.norm(r2))
    if not np.isfinite(scale) or scale <= np.finfo(np.float64).eps:
        raise ValueError("La pose ne peut pas être calculée depuis cette homographie.")

    r1 = r1 / scale
    r2 = r2 / scale
    translation = translation / scale
    if translation[2] < 0:
        r1 = -r1
        r2 = -r2
        translation = -translation

    approximate_rotation = np.column_stack((r1, r2, np.cross(r1, r2)))
    left, _, right = np.linalg.svd(approximate_rotation)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right

    return np.column_stack((rotation, translation))