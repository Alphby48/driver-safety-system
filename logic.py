import cv2
from functions import calc_ear, calc_mar, get_head_pose
from config import DISTRACTION_TIME_REQ, FACE_3D_POINTS, PITCH_LIMIT, YAW_LIMIT, LEFT_EYE, RIGHT_EYE, MOUTH_INDICES, EAR_THRESHOLD, MAR_THRESHOLD, CONSEC_FRAMES, YAWN_CONSEC_FRAMES

drowsy_count = 0
yawn_count = 0
distract_start_time = None

def microsleep_detection (lm, frame, w, h):
    global drowsy_count, yawn_count
    l_ear, l_pts = calc_ear(lm, LEFT_EYE, w, h)
    r_ear, r_pts = calc_ear(lm, RIGHT_EYE, w, h)
    ear = (l_ear + r_ear) / 2.0
    mar, m_pts = calc_mar(lm, MOUTH_INDICES, w, h)

    for p in l_pts + r_pts:
        cv2.circle(frame, p, 2, (0, 255, 0), -1)

    for p in m_pts:
        cv2.circle(frame, p, 2, (0, 0, 255), -1)

    is_eye_closed = ear < EAR_THRESHOLD
    is_mouth_open = mar > MAR_THRESHOLD

    if is_eye_closed :
        drowsy_count += 1
    else:
        drowsy_count = max(0, drowsy_count - 2)

    if is_mouth_open:
        yawn_count += 1
    else:
        yawn_count = 0

    if drowsy_count >= CONSEC_FRAMES and yawn_count >= YAWN_CONSEC_FRAMES:
        label = "Menguap dan Mengantuk!!"
        is_microsleep = True
        color = (0, 0, 255)
    elif drowsy_count >= CONSEC_FRAMES:
        label = "Mengantuk!!"
        is_microsleep = True
        color = (0, 100, 255)
    elif yawn_count >= YAWN_CONSEC_FRAMES:
        label = "Menguap!!"
        is_microsleep = False
        color = (0, 255, 255)
    else:
        label = "NORMAL"
        is_microsleep = False
        color = (0, 255, 0)

    if is_microsleep:
        cv2.putText(frame, "Micro Sleep Detected!!", (w // 2 - 150, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    if label != "NORMAL":
        cv2.putText(frame, f"Terdeteksi: {label}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def head_pose_focus (landmarks, frame, w, h, current_time, pitch_offset, yaw_offset):
    global distract_start_time
    raw_pitch, raw_yaw, img_pts = get_head_pose(landmarks, w, h, FACE_3D_POINTS)
    
    calibrated_pitch = raw_pitch - pitch_offset
    calibrated_yaw = raw_yaw - yaw_offset

    is_distracted = (abs(calibrated_yaw) > YAW_LIMIT) or (abs(calibrated_pitch) > PITCH_LIMIT)

    for pt in img_pts:
        cv2.circle(frame, (int(pt[0]), int(pt[1])), 2, (255, 0, 0), -1)

    if is_distracted:
        if distract_start_time is None:
            distract_start_time = current_time
        
        elapsed_time = current_time - distract_start_time
        
        if elapsed_time >= DISTRACTION_TIME_REQ:
            cv2.putText(frame, "PERINGATAN: TIDAK FOKUS!", (w // 2 - 150, 110), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        else:
            cv2.putText(frame, f"Mulai Tidak Fokus: {elapsed_time:.1f}s", (w // 2 - 100, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    else:
        distract_start_time = None

    return raw_pitch, raw_yaw

