import cv2
import numpy as np
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from config import MODEL_PATH
from logic import microsleep_detection, head_pose_focus

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(1)
frame_count = 0
detection_result = None
yaw_offset = 0.0
pitch_offset = 0.0

try:
    while cap.isOpened():
        start_time = time.time()    
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        current_time = time.time()
        frame_count += 1

        if frame_count % 2 == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)

        if detection_result and detection_result.face_landmarks:
            landmarks = detection_result.face_landmarks[0]
            microsleep_detection(landmarks, frame, w, h)
            raw_pitch, raw_yaw = head_pose_focus(landmarks, frame, w, h, current_time, pitch_offset, yaw_offset)

        cv2.imshow("Driver Safety System", frame)
        
        process_duration = time.time() - start_time
        sleep_duration = max(0.033 - process_duration, 0.005)
        time.sleep(sleep_duration)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and detection_result and detection_result.face_landmarks:
            pitch_offset = raw_pitch
            yaw_offset = raw_yaw
            print(f"[KALIBRASI BERHASIL] Baseline diisi -> Pitch Offset: {pitch_offset:.1f}, Yaw Offset: {yaw_offset:.1f}")


finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    cv2.waitKey(1)