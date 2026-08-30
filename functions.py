import cv2
import numpy as np
# Fungsi Head Pose Estimation
def get_head_pose(landmarks, img_w, img_h, FACE_3D_POINTS):
    indices = [1, 152, 33, 263, 61, 291]
    image_points = np.array([
        [landmarks[idx].x * img_w, landmarks[idx].y * img_h] for idx in indices
    ], dtype=np.float64)

    focal_length = img_w
    center = (img_w / 2, img_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    success, rot_vec, trans_vec = cv2.solvePnP(
        FACE_3D_POINTS, image_points, camera_matrix, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
    )

    rmat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

    return angles[0], angles[1], image_points

# Fungsi EAR
def calc_ear(landmarks, indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    hd = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * hd) if hd > 0 else 0, pts

# Fungsi MAR
def calc_mar(landmarks, indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    v = np.linalg.norm(np.array(pts[1]) - np.array(pts[3]))
    hd = np.linalg.norm(np.array(pts[0]) - np.array(pts[2]))
    return v / hd if hd > 0 else 0, pts