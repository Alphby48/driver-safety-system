import numpy as np
# === Konfigurasi Model
MODEL_PATH = 'model/face_landmarker.task'

# === Konfigurasi Head Pose Estimation
DISTRACTION_TIME_REQ = 2.5 
YAW_LIMIT = 28.0 
PITCH_LIMIT = 22.0 


# Landmark index wajah
FACE_3D_POINTS = np.array([
    (0.0, 0.0, 0.0),            
    (0.0, -330.0, -65.0),        
    (-225.0, 170.0, -135.0),    
    (225.0, 170.0, -135.0),      
    (-150.0, -150.0, -125.0),    
    (150.0, -150.0, -125.0)      
], dtype=np.float64)


# === Konfigurasi EAR
EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 20

# Landmark index mata
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]



# === Konfigurasi MAR
MAR_THRESHOLD = 0.5
YAWN_CONSEC_FRAMES = 15

# Landmark index mulut
MOUTH_INDICES = [61, 13, 291, 14]