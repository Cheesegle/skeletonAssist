import cv2
import mediapipe as mp
import numpy as np
import math
import time
import winsound
from collections import deque

# --- CONFIGURATION (Managed by Settings Menu) ---
CONFIG = {
    "SCORE_SMOOTHING": 0.1,
    "LANDMARK_SMOOTHING": 0.5,
    "FOREARM_SMOOTHING": 0.01,
    "ARM_SENSITIVITY": 360,
    "WRIST_SENSITIVITY": 100,
    "FINGER_SENSITIVITY": 280,
    "TENSION_DECAY": 1.5,
    "TENSION_BUILDUP": 8.0,
    "EXTENDED_LOCKOUT_TIME": 0.5,
    "BEEP_ON_LOCKOUT": True,
}

# Settings range Mapping
SETTINGS_META = {
    "ARM_SENSITIVITY": (50, 1000),
    "WRIST_SENSITIVITY": (10, 500),
    "FINGER_SENSITIVITY": (10, 500),
    "TENSION_DECAY": (0.1, 10.0),
    "TENSION_BUILDUP": (0.1, 20.0),
    "FOREARM_SMOOTHING": (0.001, 0.5),
    "EXTENDED_LOCKOUT_TIME": (0.2, 5.0),
}

# Persistence
MAX_LOST_FRAMES = 5 
FLIP_X = False
FLIP_Y = False
show_settings = False
active_slider = None

# --- INITIALIZATION ---
cap = cv2.VideoCapture(0)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# State
prev_landmarks = None
lost_frame_count = 0
# Accumulators for "Lockout" prediction
tension_accum = {"Arm": 1.0, "Wrist": 1.0, "Fingers": 1.0}
smooth_scores = {"Arm": 1.0, "Wrist": 1.0, "Fingers": 1.0}
lockout_timers = {"Arm": None, "Wrist": None, "Fingers": None}
smooth_arm_vec = None

wrist_history = deque(maxlen=2)
palm_history = deque(maxlen=2)
clench_history = deque(maxlen=2) 
time_history = deque(maxlen=2)

def get_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def get_angle(p1, p2):
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

def mouse_callback(event, x, y, flags, param):
    global active_slider, show_settings
    panel_x = 0 # Settings panel is now on left side
    m_panel_x = w - 180
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Settings Toggle Button (Top of main HUD for visibility)
        if m_panel_x <= x <= w and 0 <= y <= 60:
            show_settings = not show_settings
            active_slider = None # Reset slider on menu toggle
            return

        if not show_settings: return

        for i, (key, (vmin, vmax)) in enumerate(SETTINGS_META.items()):
            sy = 100 + i * 50
            if 130 <= x <= 330 and sy - 10 <= y <= sy + 20:
                active_slider = key
        
        # Beep Toggle click area
        by = 100 + len(SETTINGS_META) * 50
        if 20 <= x <= 330 and by - 10 <= y <= by + 30:
            CONFIG["BEEP_ON_LOCKOUT"] = not CONFIG["BEEP_ON_LOCKOUT"]
    elif event == cv2.EVENT_LBUTTONUP:
        active_slider = None
    elif event == cv2.EVENT_MOUSEMOVE and active_slider:
        vmin, vmax = SETTINGS_META[active_slider]
        pct = np.clip((x - 130) / 200, 0, 1)
        CONFIG[active_slider] = vmin + pct * (vmax - vmin)

cv2.namedWindow("Aim Analysis - Tension Budgeting")
cv2.setMouseCallback("Aim Analysis - Tension Budgeting", mouse_callback)

while True:
    success, img = cap.read()
    if not success: break

    if FLIP_X: img = cv2.flip(img, 1)
    if FLIP_Y: img = cv2.flip(img, 0)

    h, w, _ = img.shape
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    curr_time = time.time()

    current_found = False
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        lost_frame_count = 0
        current_found = True
        
        curr_raw = [[lm.x * w, lm.y * h] for lm in hand_landmarks.landmark]
        if prev_landmarks is not None:
            final_lms = []
            for i in range(len(curr_raw)):
                final_lms.append([
                    prev_landmarks[i][0] + (curr_raw[i][0] - prev_landmarks[i][0]) * CONFIG["LANDMARK_SMOOTHING"],
                    prev_landmarks[i][1] + (curr_raw[i][1] - prev_landmarks[i][1]) * CONFIG["LANDMARK_SMOOTHING"]
                ])
        else:
            final_lms = curr_raw
        prev_landmarks = final_lms
    else:
        lost_frame_count += 1
        if lost_frame_count <= MAX_LOST_FRAMES and prev_landmarks is not None:
            final_lms = prev_landmarks
            current_found = True
        else:
            final_lms = None

    # Reset current frame's "instant" impulse
    impulses = {"Arm": 0.0, "Wrist": 0.0, "Fingers": 0.0}

    if current_found and final_lms:
        wrist = final_lms[0]
        palm = final_lms[9]
        total_clench = sum(get_distance(final_lms[tid], palm) for tid in [4, 8, 12, 16, 20]) / 5
        
        wrist_history.append(wrist)
        palm_history.append(palm)
        clench_history.append(total_clench)
        time_history.append(curr_time)

        if len(time_history) > 1:
            dt = time_history[-1] - time_history[-2]
            if dt > 0:
                # Calculate raw velocities/impulses (normalized 0-10)
                impulses["Arm"] = min((get_distance(wrist_history[-1], wrist_history[-2]) / dt) / CONFIG["ARM_SENSITIVITY"], 10.0)
                
                da = abs(get_angle(wrist_history[-1], palm_history[-1]) - get_angle(wrist_history[-2], palm_history[-2]))
                if da > 180: da = 360 - da
                impulses["Wrist"] = min((da / dt) / CONFIG["WRIST_SENSITIVITY"], 10.0)
                
                impulses["Fingers"] = min((abs(clench_history[-1] - clench_history[-2]) / dt) / CONFIG["FINGER_SENSITIVITY"], 10.0)

        # Draw Skeleton Elements
        # Use average of all MCP joints for a more stable palm reference
        mcp_indices = [5, 9, 13, 17]
        palm_center = [
            sum(final_lms[i][0] for i in mcp_indices) / 4,
            sum(final_lms[i][1] for i in mcp_indices) / 4
        ]
        
        dx, dy = wrist[0] - palm_center[0], wrist[1] - palm_center[1]
        dist = math.hypot(dx, dy)
        if dist > 0:
            raw_ux, raw_uy = dx/dist, dy/dist
            if smooth_arm_vec is None:
                smooth_arm_vec = [raw_ux, raw_uy]
            else:
                smooth_arm_vec[0] += (raw_ux - smooth_arm_vec[0]) * CONFIG["FOREARM_SMOOTHING"]
                smooth_arm_vec[1] += (raw_uy - smooth_arm_vec[1]) * CONFIG["FOREARM_SMOOTHING"]
                
                # Re-normalize to ensure it stays a unit vector
                s_dist = math.hypot(smooth_arm_vec[0], smooth_arm_vec[1])
                if s_dist > 0:
                    smooth_arm_vec[0] /= s_dist
                    smooth_arm_vec[1] /= s_dist

            elbow = (int(wrist[0] + smooth_arm_vec[0] * 250), int(wrist[1] + smooth_arm_vec[1] * 250))
            # Draw forearm "bone" with a glow effect
            cv2.line(img, (int(wrist[0]), int(wrist[1])), elbow, (40, 40, 40), 12)
            cv2.line(img, (int(wrist[0]), int(wrist[1])), elbow, (180, 105, 255), 2) # Neon Purple core
        
        for connection in mp_hands.HAND_CONNECTIONS:
            p1, p2 = final_lms[connection[0]], final_lms[connection[1]]
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 180, 0), 1) # Electric Blue
        for lm in final_lms:
            cv2.circle(img, (int(lm[0]), int(lm[1])), 3, (255, 255, 255), -1) # White joints
            cv2.circle(img, (int(lm[0]), int(lm[1])), 4, (255, 180, 0), 1)   # Blue ring

    # --- ADDITIVE TENSION MODEL ---
    for name in tension_accum:
        # 1. Decay the tension over time
        tension_accum[name] = max(1.0, tension_accum[name] - CONFIG["TENSION_DECAY"])
        # 2. Add buildup from current activity
        tension_accum[name] = min(10.0, tension_accum[name] + (impulses[name] * CONFIG["TENSION_BUILDUP"]))
        # 3. Smooth for UI display
        smooth_scores[name] = smooth_scores[name] + (tension_accum[name] - smooth_scores[name]) * CONFIG["SCORE_SMOOTHING"]

    # UI Dashboard - Glassmorphism Effect
    overlay = img.copy()
    panel_w = 180
    cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    cv2.putText(img, "SKELETON ASSIST", (w - panel_w + 20, 75), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)
    cv2.line(img, (w - panel_w + 20, 85), (w - 20, 85), (100, 100, 100), 1)

    for i, (name, val) in enumerate(smooth_scores.items()):
        y_off = 125 + (i * 70)
        
        # Labels
        label_color = (200, 200, 200)
        if val > 8.5: label_color = (80, 80, 255) # Reddish-orange highlight
        
        cv2.putText(img, name.upper(), (w - panel_w + 20, y_off - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, label_color, 1)
        
        # Background Bar
        cv2.rectangle(img, (w - panel_w + 20, y_off), (w - 20, y_off + 12), (40, 40, 40), -1)
        
        # Foreground Bar (Gradient logic)
        intensity = min(1.0, (val - 1) / 9.0)
        bar_len = int(intensity * (panel_w - 40))
        
        # Color based on intensity: Cyan -> Yellow -> Red
        if intensity < 0.5:
            # Cyan -> Green-ish
            color = (255, int(255 * (intensity * 2)), int(255 * (1 - intensity * 2))) 
        else:
            # Green-ish -> Red
            color = (int(255 * (1 - (intensity - 0.5) * 2)), 0, 255)

        # Draw bar segments for a "digital" look
        cv2.rectangle(img, (w - panel_w + 20, y_off), (w - panel_w + 20 + bar_len, y_off + 12), color, -1)
        
        # Percentage text
        cv2.putText(img, f"{int(intensity * 100)}%", (w - 55, y_off - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

    # Calculate if lockout threshold is met (2 or more bars full OR any bar full for 2s)
    num_full_bars = 0
    extended_lockout = False
    
    for name, val in smooth_scores.items():
        if val > 9.0:
            num_full_bars += 1
            if lockout_timers[name] is None:
                lockout_timers[name] = curr_time
            elif curr_time - lockout_timers[name] > CONFIG["EXTENDED_LOCKOUT_TIME"]:
                extended_lockout = True
        else:
            lockout_timers[name] = None

    if num_full_bars >= 2 or extended_lockout:
        # Relocate to TOP CENTER for visibility and zero overlap
        pulse = (math.sin(time.time() * 10) + 1) / 2
        text_color = (0, 0, int(255 * pulse))
        text = "!!! LOCKOUT PREDICTED !!!"
        t_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
        cv2.putText(img, text, (int(w/2 - t_size[0]/2), 50), cv2.FONT_HERSHEY_DUPLEX, 0.7, text_color, 2)
        
        if CONFIG["BEEP_ON_LOCKOUT"] and int(time.time() * 5) % 2 == 0:
             winsound.Beep(800, 50)

    # --- SETTINGS MENU OVERLAY (Left Side to avoid HUD overlap) ---
    if show_settings:
        s_panel_w = 350
        cv2.rectangle(img, (0, 0), (s_panel_w, h), (25, 25, 25), -1)
        cv2.putText(img, "SETTINGS (Drag Sliders)", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        for i, (key, (vmin, vmax)) in enumerate(SETTINGS_META.items()):
            sy = 100 + i * 50
            val = CONFIG[key]
            pct = (val - vmin) / (vmax - vmin)
            
            # Label
            label = key.replace("_", " ").title()
            if key == "EXTENDED_LOCKOUT_TIME": label = "Lockout Hold (s)"
            cv2.putText(img, f"{label}: {val:.2f}", (20, sy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            
            # Slider Track
            tx = 130
            cv2.rectangle(img, (tx, sy), (tx + 200, sy + 10), (50, 50, 50), -1)
            # Slider Handle
            hx = tx + int(pct * 200)
            cv2.rectangle(img, (hx - 5, sy - 5), (hx + 5, sy + 15), (255, 180, 0), -1)

        # Beep Toggle
        by = 100 + len(SETTINGS_META) * 50
        cv2.putText(img, f"Beep Alert: {'ON' if CONFIG['BEEP_ON_LOCKOUT'] else 'OFF'} (Click to Toggle)", (20, by + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # settings hint is now a button background
    btn_color = (40, 40, 40) if not show_settings else (60, 60, 60)
    cv2.rectangle(img, (w - panel_w, 0), (w, 50), btn_color, -1)
    btn_text = "SETTINGS" if not show_settings else "CLOSE [X]"
    cv2.putText(img, btn_text, (w - panel_w + 45, 32), cv2.FONT_HERSHEY_DUPLEX, 0.45, (255, 255, 255), 1)

    cv2.imshow("Aim Analysis - Tension Budgeting", img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break

cap.release()
cv2.destroyAllWindows()
