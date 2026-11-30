import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av
import cv2
import numpy as np
import time
import random

st.set_page_config(page_title="Body Runner AR", layout="wide")

try:
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        mp_pose = mp.solutions.pose
        mp_drawing = mp.solutions.drawing_utils
    else:
        mp_pose = None
        mp_drawing = None
except ImportError:
    mp_pose = None
    mp_drawing = None

class EndlessRunnerProcessor(VideoProcessorBase):
    def __init__(self):
        if mp_pose is not None:
            self.pose = mp_pose.Pose(
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
                model_complexity=1
            )
        else:
            self.pose = None
            
        self.state = "CALIBRATION"
        self.calib_step = 0  
        self.step_timer = time.time() # Timer per mantenere visibile la calibrazione
        
        self.base_shoulder_y = 0.45
        self.base_center_x = 0.50
        self.jump_threshold = 0.08
        self.crouch_threshold = 0.12
        self.side_threshold = 0.10
        
        self.current_lane = 1      
        self.is_jumping = False
        self.is_crouching = False
        self.is_running = False
        self.prev_knee_y = []
        
        self.countdown_start = 0
        self.game_start_time = 0
        self.score = 0
        self.obstacles = []        
        self.last_spawn_time = 0
        self.speed = 0.012
        
        self.themes = [
            {"bg": (30, 30, 45), "track": (60, 60, 80), "accent": (0, 255, 200)},     
            {"bg": (45, 20, 40), "track": (80, 40, 70), "accent": (255, 100, 255)},   
            {"bg": (20, 45, 30), "track": (40, 80, 50), "accent": (100, 255, 100)},   
            {"bg": (50, 30, 15), "track": (90, 55, 30), "accent": (0, 180, 255)}      
        ]

    def reset_game(self, recalibrate=False):
        self.score = 0
        self.obstacles = []
        self.speed = 0.012
        self.current_lane = 1
        self.is_jumping = False
        self.is_crouching = False
        if recalibrate:
            self.state = "CALIBRATION"
            self.calib_step = 0
            self.step_timer = time.time()
        else:
            self.state = "READY_COUNTDOWN"
            self.countdown_start = time.time()

    def force_start_game(self):
        self.state = "READY_COUNTDOWN"
        self.countdown_start = time.time()

    def detect_movement(self, landmarks):
        l_shoulder = landmarks[11]
        r_shoulder = landmarks[12]
        l_knee = landmarks[25]
        r_knee = landmarks[26]
        
        shoulder_y = (l_shoulder.y + r_shoulder.y) / 2
        center_x = (l_shoulder.x + r_shoulder.x) / 2
        
        self.is_jumping = (self.base_shoulder_y - shoulder_y) > self.jump_threshold
        self.is_crouching = (shoulder_y - self.base_shoulder_y) > self.crouch_threshold
        
        diff_x = center_x - self.base_center_x
        if diff_x < -self.side_threshold:
            self.current_lane = 0  
        elif diff_x > self.side_threshold:
            self.current_lane = 2  
        else:
            self.current_lane = 1  
            
        knee_diff = abs(l_knee.y - r_knee.y)
        self.prev_knee_y.append(knee_diff)
        if len(self.prev_knee_y) > 10:
            self.prev_knee_y.pop(0)
        self.is_running = (max(self.prev_knee_y) > 0.035) or self.is_jumping

        return shoulder_y, center_x

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        
        player_detected = False
        shoulder_y, center_x = 0.5, 0.5

        if self.pose is not None:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_img)
            
            if results.pose_landmarks:
                if mp_drawing is not None:
                    mp_drawing.draw_landmarks(img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                landmarks = results.pose_landmarks.landmark
                
                # Verifica visibilità spalle per confermare la presenza del giocatore
                if landmarks[11].visibility > 0.5 and landmarks[12].visibility > 0.5:
                    player_detected = True
                    shoulder_y = (landmarks[11].y + landmarks[12].y) / 2
                    center_x = (landmarks[11].x + landmarks[12].x) / 2

        if self.state == "CALIBRATION":
            guide_center_x = w // 2
            guide_center_y = h // 2
            
            # Colore sagoma: Rosso se non ti vede, Verde se ti rileva correttamente
            box_color = (0, 255, 0) if player_detected else (0, 0, 255)
            cv2.rectangle(img, (guide_center_x - 120, guide_center_y - 150), 
                          (guide_center_x + 120, guide_center_y + 180), box_color, 3, cv2.LINE_AA)
            cv2.circle(img, (guide_center_x, guide_center_y - 200), 40, box_color, 3, cv2.LINE_AA)
            
            instructions = [
                "STEP 1/5: Posizionati nella sagoma (Stai fermo 2 sec)",
                "STEP 2/5: Fai un SALTO sul posto!",
                "STEP 3/5: ACCOVACCIATI (scivolata)!",
                "STEP 4/5: Fai un passo a DESTRA!",
                "STEP 5/5: Fai un passo a SINISTRA!"
            ]
            
            cv2.rectangle(img, (w//2 - 460, 20), (w//2 + 460, 95), (0, 0, 0), -1)
            status_text = instructions[self.calib_step] if player_detected else "GIOCATORE NON RILEVATO: Avvicinati o migliora la luce!"
            text_color = (0, 255, 255) if player_detected else (0, 0, 255)
            cv2.putText(img, status_text, (w//2 - 440, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2)
            
            # Logica di avanzamento step con timer di stabilità
            if player_detected:
                now = time.time()
                if self.calib_step == 0 and (now - self.step_timer > 2.0):
                    self.base_shoulder_y = shoulder_y
                    self.base_center_x = center_x
                    self.calib_step = 1
                    self.step_timer = now
                elif self.calib_step == 1 and (self.base_shoulder_y - shoulder_y) > 0.07 and (now - self.step_timer > 1.0):
                    self.jump_threshold = max(0.05, (self.base_shoulder_y - shoulder_y) * 0.7)
                    self.calib_step = 2
                    self.step_timer = now
                elif self.calib_step == 2 and (shoulder_y - self.base_shoulder_y) > 0.09 and (now - self.step_timer > 1.0):
                    self.crouch_threshold = max(0.06, (shoulder_y - self.base_shoulder_y) * 0.7)
                    self.calib_step = 3
                    self.step_timer = now
                elif self.calib_step == 3 and (center_x - self.base_center_x) > 0.07 and (now - self.step_timer > 1.0):
                    self.side_threshold = max(0.05, abs(center_x - self.base_center_x) * 0.7)
                    self.calib_step = 4
                    self.step_timer = now
                elif self.calib_step == 4 and (self.base_center_x - center_x) > 0.07 and (now - self.step_timer > 1.0):
                    self.state = "READY_COUNTDOWN"
                    self.countdown_start = time.time()
            
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        # Fase di gioco normale
        if player_detected:
            self.detect_movement(landmarks)

        game_canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
        final_frame = self.draw_game_world(game_canvas, img)
        return av.VideoFrame.from_ndarray(final_frame, format="bgr24")

    def draw_game_world(self, canvas, cam_frame):
        h, w, _ = canvas.shape
        theme_idx = (self.score // 20) % len(self.themes)
        theme = self.themes[theme_idx]
        canvas[:] = theme["bg"]
        
        horizon_y = int(h * 0.35)
        track_top_w = int(w * 0.24)
        track_bot_w = int(w * 0.84)
        
        pts_track = np.array([
            [w//2 - track_top_w//2, horizon_y],
            [w//2 + track_top_w//2, horizon_y],
            [w//2 + track_bot_w//2, h],
            [w//2 - track_bot_w//2, h]
        ], np.int32)
        cv2.fillPoly(canvas, [pts_track], theme["track"])
        
        for i in range(4):
            top_x = int((w//2 - track_top_w//2) + (track_top_w / 3) * i)
            bot_x = int((w//2 - track_bot_w//2) + (track_bot_w / 3) * i)
            cv2.line(canvas, (top_x, horizon_y), (bot_x, h), theme["accent"], 2)

        if self.state == "READY_COUNTDOWN":
            elapsed = time.time() - self.countdown_start
            rem = 3 - int(elapsed)
            cv2.putText(canvas, "Calibrazione completata!", (w//2 - 200, h//2 - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if rem > 0:
                cv2.putText(canvas, f"Il gioco comincia tra: {rem}", (w//2 - 220, h//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, theme["accent"], 3)
            else:
                self.state = "WAITING_RUN"

        elif self.state == "WAITING_RUN":
            cv2.putText(canvas, "CORRI SUL POSTO PER PARTIRE!", (w//2 - 280, h//2 - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 100), 3)
            if self.is_running:
                self.state = "PLAYING"
                self.game_start_time = time.time()
                self.last_spawn_time = time.time()

        elif self.state == "PLAYING":
            elapsed_game = time.time() - self.game_start_time
            if self.is_running or self.is_crouching:
                self.score = int(elapsed_game * 10)
                self.speed = 0.012 + (self.score * 0.00005)
                
                if elapsed_game > 5.0 and (time.time() - self.last_spawn_time) > max(1.1, 2.2 - self.score * 0.002):
                    obs_lane = random.randint(0, 2)
                    obs_type = random.choice(["LOW", "HIGH"])
                    self.obstacles.append({"lane": obs_lane, "z": 0.0, "type": obs_type})
                    self.last_spawn_time = time.time()

                active_obstacles = []
                for obs in self.obstacles:
                    z = obs["z"]
                    if z < 1.05:
                        cur_track_w = track_top_w + (track_bot_w - track_top_w) * z
                        lane_w = cur_track_w / 3
                        obs_x = int((w//2 - cur_track_w//2) + lane_w * obs["lane"] + lane_w//2)
                        obs_y = int(horizon_y + (h - horizon_y) * z)
                        box_w = int(lane_w * 0.7)
                        
                        if obs["type"] == "LOW":
                            box_h = int(45 * z + 10)
                            cv2.rectangle(canvas, (obs_x - box_w//2, obs_y - box_h),
                                          (obs_x + box_w//2, obs_y), (0, 0, 255), -1)
                        else:
                            box_h = int(50 * z + 15)
                            lift = int(55 * z + 15)
                            cv2.rectangle(canvas, (obs_x - box_w//2, obs_y - lift - box_h),
                                          (obs_x + box_w//2, obs_y - lift), (0, 215, 255), -1)

                        if 0.85 <= z <= 0.94 and obs["lane"] == self.current_lane:
                            if obs["type"] == "LOW" and not self.is_jumping:
                                self.state = "GAME_OVER"
                            elif obs["type"] == "HIGH" and not self.is_crouching:
                                self.state = "GAME_OVER"
                        
                        active_obstacles.append(obs)
                self.obstacles = active_obstacles

        elif self.state == "GAME_OVER":
            overlay = canvas.copy()
            cv2.rectangle(overlay, (w//2 - 300, h//2 - 140), (w//2 + 300, h//2 + 140), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.8, canvas, 0.2, 0, canvas)
            cv2.putText(canvas, "GAME OVER", (w//2 - 140, h//2 - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
            cv2.putText(canvas, f"SCORE RAGGIUNTO: {self.score}", (w//2 - 170, h//2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        player_lane_w = track_bot_w / 3
        player_x = int((w//2 - track_bot_w//2) + player_lane_w * self.current_lane + player_lane_w//2)
        base_y = h - 40
        
        if self.is_jumping:
            player_y = base_y - 110
            player_h = 80
            color_p = (0, 255, 255)
        elif self.is_crouching:
            player_y = base_y
            player_h = 40
            color_p = (255, 150, 0)
        else:
            bounce = int(abs(np.sin(time.time() * 15)) * 12) if self.is_running else 0
            player_y = base_y - bounce
            player_h = 85
            color_p = theme["accent"]

        cv2.rectangle(canvas, (player_x - 25, player_y - player_h), (player_x + 25, player_y), color_p, -1)
        cv2.circle(canvas, (player_x, player_y - player_h - 18), 16, (255, 255, 255), -1)

        cv2.rectangle(canvas, (w - 250, 20), (w - 20, 80), (0, 0, 0), -1)
        cv2.putText(canvas, f"SCORE: {self.score}", (w - 230, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, theme["accent"], 2)

        pip_w, pip_h = 220, 165
        small_cam = cv2.resize(cam_frame, (pip_w, pip_h))
        cv2.rectangle(canvas, (18, h - pip_h - 22), (22 + pip_w, h - 18), theme["accent"], 2)
        canvas[h - pip_h - 20 : h - 20, 20 : 20 + pip_w] = small_cam

        return canvas

st.title("🏃‍♂️ Body Runner AR — Endless Runner con Webcam")
st.markdown("Mettiti di fronte alla webcam: la sagoma diventerà **VERDE** quando il sistema ti riconosce.")

ctx = webrtc_streamer(
    key="body-runner",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=EndlessRunnerProcessor,
    media_stream_constraints={"video": {"width": 1280, "height": 720}, "audio": False},
    async_processing=True,
)

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("🚀 Salta Calibrazione / Parti Subito", use_container_width=True):
        if ctx.video_processor:
            ctx.video_processor.force_start_game()
with col2:
    if st.button("🔄 Ricalibra / Rigioca", use_container_width=True):
        if ctx.video_processor:
            ctx.video_processor.reset_game(recalibrate=True)