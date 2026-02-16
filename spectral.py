import numpy as np
import librosa
import pygame
import math
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
import os
import sys
import tempfile
from moviepy import VideoFileClip
import noisereduce as nr
import scipy.signal
import soundfile as sf
from collections import deque

# --- CONFIGURATION ---
SCREEN_SIZE = (1280, 720)
BG_COLOR = (8, 8, 12)
VERTICAL_MARGIN = 30                # pixels of margin from top/bottom
JITTER_STRENGTH = 0.15              # angular spread within a frequency band
PERSPECTIVE_STRENGTH = 1.5          # depth effect for 3D modes (higher = more depth)
MOUSE_SENSITIVITY = 0.005           # camera rotation speed for all 3D modes
ROTATION_SENSITIVITY = 0.01         # rotation speed for 2D modes (Starburst & Cloud)
LIGHT_DIR = (1.0, 1.0, 1.0)         # fixed light direction in world space (from top‑left)
SHRINK_RATE = 0.9995                # per‑frame shrinkage factor (applied to nodes)

# --- ZOOM settings (slider) ---
MIN_ZOOM = 0.5
MAX_ZOOM = 3.0
ZOOM_FACTOR = 1.0

# --- Laser head settings ---
LASER_LEAD_TIME = 200                # milliseconds before next node to start drawing head
LASER_TRAIL_LENGTH = 5               # number of previous laser positions to keep for trail

# Compute safe vertical radius (no clipping)
base_max_radius = SCREEN_SIZE[1] // 2 - VERTICAL_MARGIN   # e.g., 360 - 30 = 330

# Horizontal stretch to fill width (leaving same margin)
target_half_width = SCREEN_SIZE[0] // 2 - VERTICAL_MARGIN   # e.g., 640 - 30 = 610
HORIZONTAL_STRETCH = target_half_width / base_max_radius    # ~ 610/330 ≈ 1.85

# --- MODES ---
MODE_L2R = 0          # Left‑to‑right (Cartesian)
MODE_STARBURST = 1    # Original starburst
MODE_CLOUD = 2        # 2D clustered cloud (can be rotated horizontally)
MODE_3D_TUNNEL = 3    # 3D tunnel (time as depth)
MODE_3D_CLOUD = 4     # 3D clustered cloud with amplitude as depth (full 3D rotation)
mode_names = ["Left‑Right", "Starburst", "2D Cloud", "3D Tunnel", "3D Cloud (Amp Z)"]
current_mode = MODE_CLOUD   # start with the 2D clustered cloud

# --- 3D Camera (shared for all 3D modes) ---
camera_yaw = 0.0
camera_pitch = 0.0
mouse_dragging_3d = False
last_mouse_pos_3d = (0, 0)

# --- 2D View Rotation (for Starburst and 2D Cloud) ---
view_angle = 0.0
mouse_dragging_2d = False
last_mouse_pos_2d = (0, 0)

# --- Global temp file for extracted audio ---
temp_audio_file = None

# --- Laser trail storage ---
laser_trail = deque(maxlen=LASER_TRAIL_LENGTH)  # stores tuples (start, end, age)

# --- 1. HELPERS ---
def normalize(v):
    """Return a normalized vector."""
    length = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if length == 0:
        return (0, 0, 0)
    return (v[0]/length, v[1]/length, v[2]/length)

LIGHT_DIR = normalize(LIGHT_DIR)

def get_turbo_color(val):
    val = np.clip(val, 0, 1)
    if val < 0.2:   return (20, int(20+val*1000), int(100+val*775))
    elif val < 0.4: return (int(20+(val-0.2)*100), 220, int(255-(val-0.2)*1275))
    elif val < 0.7: return (int(40+(val-0.4)*716), 220, 0)
    else:           return (255, int(220-(val-0.7)*733), 0)

def darken_color(color, amount=60):
    r = max(0, color[0] - amount)
    g = max(0, color[1] - amount)
    b = max(0, color[2] - amount)
    return (r, g, b)

def draw_tapered_line(surface, start, end, color, start_width, end_width):
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length == 0: return

    nx, ny = -dy / length, dx / length
    poly = [
        (x1 + nx * start_width * 0.5, y1 + ny * start_width * 0.5),
        (x1 - nx * start_width * 0.5, y1 - ny * start_width * 0.5),
        (x2 - nx * end_width * 0.5, y2 - ny * end_width * 0.5),
        (x2 + nx * end_width * 0.5, y2 + ny * end_width * 0.5),
    ]
    pygame.draw.polygon(surface, color, poly)

def rotate_point(x, y, z, yaw, pitch):
    """Rotate point by yaw (around Y) then pitch (around X)."""
    # Yaw rotation (around Y)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    x1 = x * cos_y - z * sin_y
    z1 = x * sin_y + z * cos_y
    y1 = y

    # Pitch rotation (around X)
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)
    y2 = y1 * cos_p - z1 * sin_p
    z2 = y1 * sin_p + z1 * cos_p
    x2 = x1

    return x2, y2, z2

def rotate_vector(v, yaw, pitch):
    """Rotate a vector by yaw and pitch (same as rotate_point)."""
    return rotate_point(v[0], v[1], v[2], yaw, pitch)

def rotate_2d(x, y, angle):
    """Rotate a 2D point around the origin."""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return x * cos_a - y * sin_a, x * sin_a + y * cos_a

def extract_audio_from_video(video_path):
    """Extract audio from a video file and return path to a temporary WAV file."""
    temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp.close()
    try:
        video = VideoFileClip(video_path)
        audio = video.audio
        audio.write_audiofile(temp.name, codec='pcm_s16le', logger=None)
        video.close()
    except Exception as e:
        print(f"Error extracting audio: {e}")
        if os.path.exists(temp.name):
            os.unlink(temp.name)
        return None
    return temp.name

# --- NOISE REDUCTION ---
def apply_noise_reduction(audio_path, method="light"):
    """Apply noise reduction and bandpass filter, return path to cleaned file."""
    # Load audio
    y, sr = librosa.load(audio_path, sr=None)
    
    # Extract noise profile from first 0.5 seconds
    noise_sample = y[:int(sr * 0.5)]
    
    if method == "light":
        prop_decrease = 0.6
    elif method == "aggressive":
        prop_decrease = 0.9
    else:
        prop_decrease = 0.75
    
    # Noise reduction
    reduced = nr.reduce_noise(
        y=y,
        sr=sr,
        y_noise=noise_sample,
        prop_decrease=prop_decrease,
        stationary=False,
        n_fft=2048,
        win_length=1024,
        hop_length=256
    )
    
    # Bandpass filter (500-6000 Hz)
    nyquist = sr / 2
    low = 500 / nyquist
    high = 6000 / nyquist
    b, a = scipy.signal.butter(4, [low, high], btype='band')
    filtered = scipy.signal.filtfilt(b, a, reduced)
    
    # Normalize
    filtered = filtered / np.max(np.abs(filtered))
    
    # Save to temp file
    cleaned_path = audio_path.replace('.wav', '_cleaned.wav')
    sf.write(cleaned_path, filtered, sr)
    return cleaned_path

# --- 2. ANALYSIS (returns raw events) ---
def analyze_audio(path):
    print(f"Analysing {path}...")
    y, sr = librosa.load(path)
    hop_length = 256 
    stft = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr)
    
    # Focus on frequency range of interest
    mask = (freqs > 500) & (freqs < 6000)
    f_sub, s_sub = freqs[mask], stft[mask, :]
    
    # Threshold to keep only strong peaks (lower = more points)
    threshold = np.percentile(s_sub, 92)
    events = []
    frame_ms = (hop_length / sr) * 1000
    
    total_frames = s_sub.shape[1]
    
    # Optional time gap to avoid too dense points
    min_time_gap_ms = 20
    last_time = -min_time_gap_ms
    
    # Precompute global max amplitude for size scaling
    global_max = np.max(s_sub)
    
    for i in range(total_frames):
        current_time = i * frame_ms
        if current_time - last_time < min_time_gap_ms:
            continue
            
        col = s_sub[:, i]
        max_val = np.max(col)
        if max_val < threshold:
            continue
        
        idx = np.argmax(col)
        freq = f_sub[idx]
        
        # Normalised values
        freq_norm = (freq - 500) / 5500        # 0..1
        amp_norm = max_val / global_max        # 0..1
        
        events.append({
            'time': current_time,
            'index': i,
            'freq_norm': freq_norm,
            'amp_norm': amp_norm,
            'freq_khz': freq / 1000.0,
        })
        
        last_time = current_time
            
    print(f"Analysis complete: {len(events)} events.")
    return events, total_frames

# --- 3. POSITION COMPUTATION (per mode) ---
def get_position(event, mode, total_frames):
    i = event['index']
    time_norm = i / total_frames          # 0..1
    freq_norm = event['freq_norm']
    amp_norm = event['amp_norm']

    if mode == MODE_L2R:
        # Left‑to‑right: x = time, y = frequency
        x = time_norm * (SCREEN_SIZE[0] - 2*VERTICAL_MARGIN) + VERTICAL_MARGIN
        y = freq_norm * (SCREEN_SIZE[1] - 2*VERTICAL_MARGIN) + VERTICAL_MARGIN
        return x, y, 1.0   # z unused

    elif mode == MODE_STARBURST:
        # Original starburst: angle = frequency, radius = time
        angle = freq_norm * 2 * math.pi
        radius = time_norm * base_max_radius
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        return x, y, 1.0

    elif mode == MODE_CLOUD:
        # 2D clustered cloud: angle = frequency + jitter, radius = time
        base_angle = freq_norm * 2 * math.pi
        jitter = JITTER_STRENGTH * (2 * ((amp_norm + time_norm) % 1) - 1)
        angle = base_angle + jitter
        radius = time_norm * base_max_radius
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        return x, y, 1.0

    elif mode == MODE_3D_TUNNEL:
        # 3D tunnel: same as cloud, but z = time (depth)
        base_angle = freq_norm * 2 * math.pi
        jitter = JITTER_STRENGTH * (2 * ((amp_norm + time_norm) % 1) - 1)
        angle = base_angle + jitter
        radius = time_norm * base_max_radius
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        z = time_norm * base_max_radius * PERSPECTIVE_STRENGTH   # depth
        return x, y, z

    elif mode == MODE_3D_CLOUD:
        # 3D cloud with amplitude as Z: louder = closer (negative Z), softer = farther (positive Z)
        base_angle = freq_norm * 2 * math.pi
        jitter = JITTER_STRENGTH * (2 * ((amp_norm + time_norm) % 1) - 1)
        angle = base_angle + jitter
        radius = time_norm * base_max_radius
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        # Louder (amp_norm > 0.5) -> negative Z (closer)
        # Softer (amp_norm < 0.5) -> positive Z (farther)
        z = (0.5 - amp_norm) * base_max_radius * PERSPECTIVE_STRENGTH
        return x, y, z

    else:
        return 0, 0, 1.0

# --- 4. UI & GRAPH ---
def draw_ui(screen, font):
    h = 250
    x = 40
    y_start = (SCREEN_SIZE[1] - h) // 2
    
    # Gradient bar (frequency legend)
    for i in range(h):
        val = 1.0 - (i / h)
        col = get_turbo_color(val)
        pygame.draw.line(screen, col, (x, y_start + i), (x + 10, y_start + i))
        
    labels = [("6k", y_start), ("3k", y_start+h//2), ("0.5k", y_start+h)]
    for txt, y in labels:
        t = font.render(txt, True, (100, 100, 100))
        screen.blit(t, (x - 30, y - 7))

class Button:
    def __init__(self, x, y, w, h, text, code, color=(40,40,40), active_color=(0,150,200)):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.code = code
        self.color = color
        self.active_color = active_color
    
    def draw(self, screen, font, is_active=False):
        col = self.active_color if is_active else self.color
        pygame.draw.rect(screen, col, self.rect, border_radius=4)
        pygame.draw.rect(screen, (200,200,200), self.rect, 1, border_radius=4)
        txt = font.render(self.text, True, (255,255,255))
        screen.blit(txt, (self.rect.centerx - txt.get_width()//2, self.rect.centery - txt.get_height()//2))
    
    def clicked(self, pos):
        return self.rect.collidepoint(pos)

class Slider:
    def __init__(self, x, y, w, h, min_val, max_val, initial_val, label=""):
        self.rect = pygame.Rect(x, y, w, h)
        self.min = min_val
        self.max = max_val
        self.value = initial_val
        self.label = label
        self.dragging = False
        self.handle_radius = h // 2 + 2
    
    def handle_x(self):
        # Map value to x position within slider
        t = (self.value - self.min) / (self.max - self.min)
        return self.rect.x + t * self.rect.w
    
    def draw(self, screen, font):
        # Draw track
        pygame.draw.rect(screen, (60,60,60), self.rect, border_radius=self.rect.h//2)
        # Draw filled portion (optional)
        filled_rect = pygame.Rect(self.rect.x, self.rect.y, self.handle_x() - self.rect.x, self.rect.h)
        pygame.draw.rect(screen, (0,150,200), filled_rect, border_radius=self.rect.h//2)
        # Draw handle
        handle_pos = (int(self.handle_x()), self.rect.centery)
        pygame.draw.circle(screen, (255,255,255), handle_pos, self.handle_radius)
        pygame.draw.circle(screen, (200,200,200), handle_pos, self.handle_radius-2)
        # Label
        if self.label:
            txt = font.render(f"{self.label}: {self.value:.1f}x", True, (200,200,200))
            screen.blit(txt, (self.rect.x, self.rect.y - 20))
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                # Check if click on handle
                handle_pos = (self.handle_x(), self.rect.centery)
                dist = math.hypot(event.pos[0]-handle_pos[0], event.pos[1]-handle_pos[1])
                if dist <= self.handle_radius:
                    self.dragging = True
                # Also allow clicking anywhere on track to jump
                elif self.rect.collidepoint(event.pos):
                    t = (event.pos[0] - self.rect.x) / self.rect.w
                    self.value = self.min + t * (self.max - self.min)
                    self.value = max(self.min, min(self.max, self.value))
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.dragging = False
        elif event.type == pygame.MOUSEMOTION:
            if self.dragging:
                t = (event.pos[0] - self.rect.x) / self.rect.w
                self.value = self.min + t * (self.max - self.min)
                self.value = max(self.min, min(self.max, self.value))

# --- 5. FILE LOADER with integrated noise reduction choice ---
def pick_file_with_nr_option():
    """Open file picker, then a small dialog with NR choices, return (path, nr_method)."""
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select an audio or video file",
        filetypes=[
            ("Audio/Video files", "*.wav *.mp3 *.flac *.ogg *.mp4 *.mov *.avi *.mkv *.webm"),
            ("All files", "*.*")
        ]
    )
    if not file_path:
        root.destroy()
        return None, None
    
    # Create a simple dialog with buttons
    nr_dialog = tk.Toplevel(root)
    nr_dialog.title("Noise Reduction")
    nr_dialog.geometry("300x150")
    nr_dialog.transient(root)
    nr_dialog.grab_set()
    
    label = tk.Label(nr_dialog, text="Apply noise reduction?")
    label.pack(pady=10)
    
    result = {"method": "none"}
    
    def set_method(m):
        result["method"] = m
        nr_dialog.destroy()
    
    btn_frame = tk.Frame(nr_dialog)
    btn_frame.pack(pady=10)
    
    btn_none = tk.Button(btn_frame, text="None", command=lambda: set_method("none"), width=10)
    btn_none.pack(side=tk.LEFT, padx=5)
    
    btn_light = tk.Button(btn_frame, text="Light", command=lambda: set_method("light"), width=10)
    btn_light.pack(side=tk.LEFT, padx=5)
    
    btn_agg = tk.Button(btn_frame, text="Aggressive", command=lambda: set_method("aggressive"), width=10)
    btn_agg.pack(side=tk.LEFT, padx=5)
    
    # Center the dialog
    nr_dialog.update_idletasks()
    x = root.winfo_x() + (root.winfo_width() - nr_dialog.winfo_width()) // 2
    y = root.winfo_y() + (root.winfo_height() - nr_dialog.winfo_height()) // 2
    nr_dialog.geometry(f"+{x}+{y}")
    
    root.wait_window(nr_dialog)
    root.destroy()
    return file_path, result["method"]

# --- 6. MAIN LOOP ---
def run_visualization(initial_path):
    global camera_yaw, camera_pitch, mouse_dragging_3d, last_mouse_pos_3d
    global view_angle, mouse_dragging_2d, last_mouse_pos_2d, current_mode
    global temp_audio_file, ZOOM_FACTOR, laser_trail

    # Start with initial file
    events, total_frames = analyze_audio(initial_path)
    audio_path = initial_path
    
    pygame.init()
    screen = pygame.display.set_mode(SCREEN_SIZE)
    pygame.display.set_caption("Neural Audio Visualizer – 3D Cloud with Amp Z")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 12, bold=True)
    
    fill_surf = pygame.Surface(SCREEN_SIZE, pygame.SRCALPHA)
    
    # Create buttons
    btns = [
        Button(20, SCREEN_SIZE[1]-50, 80, 30, "PLAY", "play"),
        Button(110, SCREEN_SIZE[1]-50, 80, 30, "PAUSE", "pause"),
        Button(200, SCREEN_SIZE[1]-50, 80, 30, "RESET", "reset"),
        Button(290, SCREEN_SIZE[1]-50, 80, 30, "CLEAR", "clear"),
        Button(380, SCREEN_SIZE[1]-50, 80, 30, "LOAD", "load"),
    ]
    
    # Mode buttons (arranged horizontally below)
    mode_btns = []
    mode_x_start = 500
    for idx, name in enumerate(mode_names):
        btn = Button(mode_x_start + idx*110, SCREEN_SIZE[1]-50, 100, 30, name, f"mode{idx}")
        mode_btns.append(btn)
    
    # Zoom slider
    zoom_slider = Slider(470, SCREEN_SIZE[1]-100, 300, 20, MIN_ZOOM, MAX_ZOOM, ZOOM_FACTOR, "Zoom")
    
    pygame.mixer.music.load(audio_path)
    pygame.mixer.music.play()
    state = "playing"
    
    cx, cy = SCREEN_SIZE[0] // 2, SCREEN_SIZE[1] // 2
    head_index = 0
    history = []   # list of events that have occurred, each with a 'shrink' factor

    running = True
    while running:
        dt = clock.tick(60) / 1000.0   # delta time in seconds (unused)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            # Handle slider events first
            zoom_slider.handle_event(event)

            # Mouse events for rotation – only if not dragging slider
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not zoom_slider.dragging:
                    if current_mode in (MODE_3D_TUNNEL, MODE_3D_CLOUD):
                        mouse_dragging_3d = True
                        last_mouse_pos_3d = event.pos
                    elif current_mode in (MODE_STARBURST, MODE_CLOUD):
                        mouse_dragging_2d = True
                        last_mouse_pos_2d = event.pos
            if event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    mouse_dragging_3d = False
                    mouse_dragging_2d = False
            if event.type == pygame.MOUSEMOTION:
                if not zoom_slider.dragging:
                    if mouse_dragging_3d:
                        dx = event.pos[0] - last_mouse_pos_3d[0]
                        dy = event.pos[1] - last_mouse_pos_3d[1]
                        camera_yaw += dx * MOUSE_SENSITIVITY
                        camera_pitch += dy * MOUSE_SENSITIVITY
                        camera_pitch = max(-math.pi/2 + 0.01, min(math.pi/2 - 0.01, camera_pitch))
                        last_mouse_pos_3d = event.pos
                    elif mouse_dragging_2d:
                        dx = event.pos[0] - last_mouse_pos_2d[0]
                        view_angle += dx * ROTATION_SENSITIVITY
                        last_mouse_pos_2d = event.pos

            if event.type == pygame.MOUSEBUTTONDOWN:
                # Playback control buttons
                for btn in btns:
                    if btn.clicked(event.pos):
                        if btn.code == "play":
                            if state == "stopped":
                                pygame.mixer.music.play()
                                state = "playing"
                            elif state == "paused":
                                pygame.mixer.music.unpause()
                                state = "playing"
                        elif btn.code == "pause":
                            if state == "playing":
                                pygame.mixer.music.pause()
                                state = "paused"
                        elif btn.code == "reset":
                            pygame.mixer.music.stop()
                            state = "stopped"
                            head_index = 0
                            history = []
                            laser_trail.clear()
                        elif btn.code == "clear":
                            history = []
                            laser_trail.clear()
                        elif btn.code == "load":
                            # Clean up previous temporary file if any
                            if temp_audio_file and os.path.exists(temp_audio_file):
                                try:
                                    os.unlink(temp_audio_file)
                                except PermissionError:
                                    pass
                                temp_audio_file = None

                            # Open file picker with integrated NR choice
                            new_path, nr_method = pick_file_with_nr_option()
                            if new_path:
                                # Determine if it's a video file
                                video_exts = ('.mp4', '.mov', '.avi', '.mkv', '.webm', '.flv')
                                if new_path.lower().endswith(video_exts):
                                    audio_path = extract_audio_from_video(new_path)
                                    if audio_path is None:
                                        print("Failed to extract audio. Aborting load.")
                                        break
                                    temp_audio_file = audio_path
                                else:
                                    audio_path = new_path
                                    temp_audio_file = None
                                
                                # Apply noise reduction if requested
                                if nr_method and nr_method != "none":
                                    print(f"Applying {nr_method} noise reduction...")
                                    cleaned_path = apply_noise_reduction(audio_path, method=nr_method)
                                    # If we had a temp file from video, remove it now (cleaned_path is new)
                                    if temp_audio_file and temp_audio_file != cleaned_path:
                                        try:
                                            os.unlink(temp_audio_file)
                                        except PermissionError:
                                            pass
                                    audio_path = cleaned_path
                                    temp_audio_file = cleaned_path
                                
                                # Analyse and load
                                events, total_frames = analyze_audio(audio_path)
                                pygame.mixer.music.load(audio_path)
                                pygame.mixer.music.play()
                                state = "playing"
                                head_index = 0
                                history = []
                                laser_trail.clear()
                # Mode buttons
                for btn in mode_btns:
                    if btn.clicked(event.pos):
                        mode_code = btn.code
                        current_mode = int(mode_code[4:])

        # Update ZOOM_FACTOR from slider
        ZOOM_FACTOR = zoom_slider.value

        curr_time = 0
        if state == "playing":
            curr_time = pygame.mixer.music.get_pos()

        # SHRINK all existing nodes (except in L2R mode)
        if current_mode != MODE_L2R:
            for n in history:
                n['shrink'] *= SHRINK_RATE

        # SPAWN new nodes as the music progresses – append to history forever
        if state == "playing":
            while head_index < len(events):
                ev = events[head_index]
                if ev['time'] > curr_time:
                    break
                # Add shrink factor to the node
                node = ev.copy()
                node['shrink'] = 1.0
                history.append(node)
                head_index += 1

        # DRAW everything
        screen.fill(BG_COLOR)
        fill_surf.fill((0,0,0,0))

        # A. Connecting lines (time‑ordered trail) – draw all lines, but more subtle
        if len(history) >= 2:
            for i in range(1, len(history)):
                prev_ev = history[i-1]
                curr_ev = history[i]
                
                # Apply shrink to positions (except L2R)
                if current_mode != MODE_L2R:
                    shrink_prev = prev_ev['shrink']
                    shrink_curr = curr_ev['shrink']
                else:
                    shrink_prev = shrink_curr = 1.0

                if current_mode in (MODE_3D_TUNNEL, MODE_3D_CLOUD):
                    # 3D modes
                    x1, y1, z1 = get_position(prev_ev, current_mode, total_frames)
                    x2, y2, z2 = get_position(curr_ev, current_mode, total_frames)
                    # Apply shrink
                    x1 *= shrink_prev; y1 *= shrink_prev; z1 *= shrink_prev
                    x2 *= shrink_curr; y2 *= shrink_curr; z2 *= shrink_curr
                    # Rotate
                    x1, y1, z1 = rotate_point(x1, y1, z1, camera_yaw, camera_pitch)
                    x2, y2, z2 = rotate_point(x2, y2, z2, camera_yaw, camera_pitch)
                    # Perspective projection
                    scale1 = 1.0 / (1.0 + z1 * PERSPECTIVE_STRENGTH / base_max_radius)
                    scale2 = 1.0 / (1.0 + z2 * PERSPECTIVE_STRENGTH / base_max_radius)
                    p1 = (cx + x1 * HORIZONTAL_STRETCH * scale1 * ZOOM_FACTOR, cy - y1 * scale1 * ZOOM_FACTOR)
                    p2 = (cx + x2 * HORIZONTAL_STRETCH * scale2 * ZOOM_FACTOR, cy - y2 * scale2 * ZOOM_FACTOR)
                elif current_mode == MODE_L2R:
                    # L2R uses screen coordinates directly; shrink not applied, but zoom works
                    px, py, _ = get_position(prev_ev, current_mode, total_frames)
                    cx_, cy_, _ = get_position(curr_ev, current_mode, total_frames)
                    # Apply zoom from screen centre (cx,cy)
                    p1 = (cx + (px - cx) * ZOOM_FACTOR, cy + (py - cy) * ZOOM_FACTOR)
                    p2 = (cx + (cx_ - cx) * ZOOM_FACTOR, cy + (cy_ - cy) * ZOOM_FACTOR)
                else:  # Starburst or 2D Cloud
                    x1, y1, _ = get_position(prev_ev, current_mode, total_frames)
                    x2, y2, _ = get_position(curr_ev, current_mode, total_frames)
                    # Apply shrink
                    x1 *= shrink_prev; y1 *= shrink_prev
                    x2 *= shrink_curr; y2 *= shrink_curr
                    # Apply 2D view rotation
                    x1, y1 = rotate_2d(x1, y1, view_angle)
                    x2, y2 = rotate_2d(x2, y2, view_angle)
                    p1 = (cx + x1 * HORIZONTAL_STRETCH * ZOOM_FACTOR, cy - y1 * ZOOM_FACTOR)
                    p2 = (cx + x2 * HORIZONTAL_STRETCH * ZOOM_FACTOR, cy - y2 * ZOOM_FACTOR)

                # Draw very faint line
                draw_tapered_line(screen, p1, p2, (255, 255, 255, 40), 1.0, 0.2)

        # B. Draw nodes – draw all nodes
        for idx, ev in enumerate(history):
            shrink = ev['shrink'] if current_mode != MODE_L2R else 1.0

            if current_mode in (MODE_3D_TUNNEL, MODE_3D_CLOUD):
                x, y, z = get_position(ev, current_mode, total_frames)
                x *= shrink; y *= shrink; z *= shrink
                # Rotate point
                x, y, z = rotate_point(x, y, z, camera_yaw, camera_pitch)
                # Perspective scale
                scale = 1.0 / (1.0 + z * PERSPECTIVE_STRENGTH / base_max_radius)
                sx = cx + x * HORIZONTAL_STRETCH * scale * ZOOM_FACTOR
                sy = cy - y * scale * ZOOM_FACTOR
                node_size = (6 + ev['amp_norm'] * 20) * scale

                # For 3D spheres, compute lighting offset
                light_cam = rotate_vector(LIGHT_DIR, camera_yaw, camera_pitch)
                lx, ly, lz = light_cam
                offset_x = lx * node_size * 0.5
                offset_y = -ly * node_size * 0.5
                highlight_pos = (int(sx + offset_x), int(sy + offset_y))
                shadow_pos = (int(sx - offset_x), int(sy - offset_y))
            elif current_mode == MODE_L2R:
                x, y, _ = get_position(ev, current_mode, total_frames)
                sx = cx + (x - cx) * ZOOM_FACTOR
                sy = cy + (y - cy) * ZOOM_FACTOR
                node_size = 6 + ev['amp_norm'] * 20
                highlight_pos = (int(sx - node_size//3), int(sy - node_size//3))
                shadow_pos = (int(sx + node_size//3), int(sy + node_size//3))
            else:  # Starburst or 2D Cloud
                x, y, _ = get_position(ev, current_mode, total_frames)
                x *= shrink; y *= shrink
                x, y = rotate_2d(x, y, view_angle)
                sx = cx + x * HORIZONTAL_STRETCH * ZOOM_FACTOR
                sy = cy - y * ZOOM_FACTOR
                node_size = 6 + ev['amp_norm'] * 20
                highlight_pos = (int(sx - node_size//3), int(sy - node_size//3))
                shadow_pos = (int(sx + node_size//3), int(sy + node_size//3))

            pos = (int(sx), int(sy))
            size = int(max(1, node_size))

            col = get_turbo_color(ev['freq_norm'])
            outline = darken_color(col, 80)

            # Shadow
            shadow_color = (0, 0, 0, 100)
            pygame.draw.circle(fill_surf, shadow_color, shadow_pos, size // 2)

            # Main node
            pygame.draw.circle(fill_surf, (*col, 230), pos, size)

            # Highlight
            highlight_radius = size // 4
            if highlight_radius > 1:
                pygame.draw.circle(fill_surf, (255, 255, 255, 200), highlight_pos, highlight_radius)

            # Rim
            pygame.draw.circle(fill_surf, (*outline, 255), pos, size, 2)

            # Frequency label (sparse)
            if idx % 15 == 0 and idx > len(history) - 200:
                lbl = f"{ev['freq_khz']:.1f}k"
                txt = font.render(lbl, True, (200, 200, 200))
                screen.blit(txt, (pos[0] + 12, pos[1] - 8))

        screen.blit(fill_surf, (0,0))

        # C. Laser head with trail – draw a bright, thick line from last node to predicted next position
        if history and head_index < len(events):
            last_ev = history[-1]
            next_ev = events[head_index]
            shrink_last = last_ev['shrink'] if current_mode != MODE_L2R else 1.0
            # For the next node, we don't apply shrink because it hasn't been spawned yet
            shrink_next = 1.0

            # Get positions
            if current_mode in (MODE_3D_TUNNEL, MODE_3D_CLOUD):
                x1, y1, z1 = get_position(last_ev, current_mode, total_frames)
                x2, y2, z2 = get_position(next_ev, current_mode, total_frames)
                x1 *= shrink_last; y1 *= shrink_last; z1 *= shrink_last
                x2 *= shrink_next; y2 *= shrink_next; z2 *= shrink_next
                x1, y1, z1 = rotate_point(x1, y1, z1, camera_yaw, camera_pitch)
                x2, y2, z2 = rotate_point(x2, y2, z2, camera_yaw, camera_pitch)
                scale1 = 1.0 / (1.0 + z1 * PERSPECTIVE_STRENGTH / base_max_radius)
                scale2 = 1.0 / (1.0 + z2 * PERSPECTIVE_STRENGTH / base_max_radius)
                p1 = (cx + x1 * HORIZONTAL_STRETCH * scale1 * ZOOM_FACTOR, cy - y1 * scale1 * ZOOM_FACTOR)
                p2 = (cx + x2 * HORIZONTAL_STRETCH * scale2 * ZOOM_FACTOR, cy - y2 * scale2 * ZOOM_FACTOR)
            elif current_mode == MODE_L2R:
                x1, y1, _ = get_position(last_ev, current_mode, total_frames)
                x2, y2, _ = get_position(next_ev, current_mode, total_frames)
                p1 = (cx + (x1 - cx) * ZOOM_FACTOR, cy + (y1 - cy) * ZOOM_FACTOR)
                p2 = (cx + (x2 - cx) * ZOOM_FACTOR, cy + (y2 - cy) * ZOOM_FACTOR)
            else:
                x1, y1, _ = get_position(last_ev, current_mode, total_frames)
                x2, y2, _ = get_position(next_ev, current_mode, total_frames)
                x1 *= shrink_last; y1 *= shrink_last
                x2 *= shrink_next; y2 *= shrink_next
                x1, y1 = rotate_2d(x1, y1, view_angle)
                x2, y2 = rotate_2d(x2, y2, view_angle)
                p1 = (cx + x1 * HORIZONTAL_STRETCH * ZOOM_FACTOR, cy - y1 * ZOOM_FACTOR)
                p2 = (cx + x2 * HORIZONTAL_STRETCH * ZOOM_FACTOR, cy - y2 * ZOOM_FACTOR)

            time_until = next_ev['time'] - curr_time
            if 0 < time_until < LASER_LEAD_TIME:
                prog = 1.0 - (time_until / LASER_LEAD_TIME)
                # Current head position interpolated along the line
                tx = p1[0] + (p2[0] - p1[0]) * prog
                ty = p1[1] + (p2[1] - p1[1]) * prog
                head_pos = (tx, ty)

                # Store current laser line in trail (for next frames)
                laser_trail.append((p1, head_pos))

                # Draw all trail lines with decreasing opacity
                for i, (start, end) in enumerate(laser_trail):
                    age = len(laser_trail) - i
                    alpha = int(255 * (age / LASER_TRAIL_LENGTH))  # newer = brighter
                    # Tapered line: thick at head, thin at tail
                    start_width = 10 * (age / LASER_TRAIL_LENGTH)
                    end_width = 2 * (age / LASER_TRAIL_LENGTH)
                    draw_tapered_line(screen, start, end, (255, 255, 255, alpha), start_width, end_width)

                # Draw bright circle at current head
                pygame.draw.circle(screen, (255, 255, 255), (int(tx), int(ty)), 8)
                pygame.draw.circle(screen, (200, 200, 200), (int(tx), int(ty)), 5)
            else:
                # Clear trail when not within lead time
                laser_trail.clear()

        # Draw UI elements
        draw_ui(screen, font)
        pygame.draw.rect(screen, (20, 20, 25), (0, SCREEN_SIZE[1]-60, SCREEN_SIZE[0], 60))

        # Draw playback buttons
        for btn in btns:
            is_active = (btn.code == "play" and state == "playing") or (btn.code == "pause" and state == "paused")
            btn.draw(screen, font, is_active)

        # Draw mode buttons
        for btn in mode_btns:
            is_active = (btn.code == f"mode{current_mode}")
            btn.draw(screen, font, is_active)

        # Draw zoom slider
        zoom_slider.draw(screen, font)

        pygame.display.flip()

    # Cleanup on exit
    pygame.mixer.music.stop()
    pygame.mixer.quit()  # release audio device and files
    if temp_audio_file and os.path.exists(temp_audio_file):
        try:
            os.unlink(temp_audio_file)
        except PermissionError:
            print("Could not delete temporary audio file. You may delete it manually:", temp_audio_file)
    pygame.quit()

if __name__ == "__main__":
    # Default file – change to your own or leave as None to always pick
    default_file = "birdsong.wav"

    # If default file is not provided or doesn't exist, open file dialog
    if not default_file or not os.path.exists(default_file):
        print("Default file not found. Please select an audio file.")
        # Use the integrated picker for initial file as well
        default_file, nr_method = pick_file_with_nr_option()
        if not default_file:
            print("No file selected. Exiting.")
            sys.exit(1)
        # Apply NR if chosen (for initial load)
        if nr_method and nr_method != "none":
            print(f"Applying {nr_method} noise reduction to initial file...")
            cleaned = apply_noise_reduction(default_file, method=nr_method)
            default_file = cleaned
            temp_audio_file = cleaned

    run_visualization(default_file)