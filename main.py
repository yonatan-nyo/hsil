"""
Phase 4: Full Tkinter GUI Application
AI Surgical Tracking MVP — Main Application Window

Features:
  - Live camera feed with AR overlay
  - Start / Stop Tracking button
  - Set Target Depth slider
  - Real-time metrics panel (distance, deviation, status)
  - TRACKING LOST failsafe overlay
  - Screenshot button

Run: python surgical_app.py
"""

# ── macOS fix: must be set BEFORE cv2 is imported ─────────────────────────────
# Prevents "can not spin main run loop from other thread" error on AVFoundation
import os
os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"
# ──────────────────────────────────────────────────────────────────────────────

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageTk

# Matplotlib for real-time plotting
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for Tkinter embedding
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Import our tracking engine
from core.tracker import (
    TrackerState, start_tracking,
    DEVIATION_THRESHOLD_DEG, TARGET_DEPTH_CM
)
from core.sensor import SensorListener


def _warm_up_camera(camera_index: int = 0) -> bool:
    """
    Open and immediately release the camera on the MAIN thread.
    This triggers macOS to show the camera permission dialog (if needed)
    and initializes the AVFoundation session before any background thread
    tries to use it.
    Returns True if camera accessible, False otherwise.
    """
    cap = cv2.VideoCapture(camera_index)
    ok = cap.isOpened()
    cap.release()
    if ok:
        print("[✓] Camera permission granted and warm-up complete.")
    else:
        print("[✗] Camera not accessible. Check System Settings → Privacy → Camera → Terminal")
    return ok


# ── Constants ──────────────────────────────────────────────────────────────────
APP_TITLE = "AI Surgical Tracker — MVP"
VIDEO_WIDTH = 960
VIDEO_HEIGHT = 960
SCENE_WIDTH = 380
PANEL_WIDTH = 280
REFRESH_MS = 33   # ~30 FPS UI refresh

# Theme colors
BG_DARK    = "#0d1117"
BG_CARD    = "#161b22"
BG_ACCENT  = "#21262d"
FG_WHITE   = "#e6edf3"
FG_MUTED   = "#8b949e"
GREEN      = "#3fb950"
RED        = "#f85149"
YELLOW     = "#d29922"
CYAN       = "#58a6ff"
PURPLE     = "#bc8cff"
FONT_MONO  = ("Courier New", 11)
FONT_TITLE = ("Helvetica Neue", 13, "bold")
FONT_LABEL = ("Helvetica Neue", 10)
FONT_VALUE = ("Courier New", 15, "bold")
FONT_BIG   = ("Helvetica Neue", 22, "bold")
FONT_WARN  = ("Helvetica Neue", 16, "bold")


class SurgicalTrackerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.configure(bg=BG_DARK)
        self.root.resizable(False, False)

        self.state = TrackerState()
        self.state.target_depth_cm = TARGET_DEPTH_CM

        self.sensor = SensorListener()
        self.sensor.start()

        # ── dB history tracking for real-time graph ───────────────────────────
        self.db_history = []
        self.max_history = 300  # 10 seconds at 30 FPS
        
        self._tracking_thread: threading.Thread | None = None
        self._running = True

        self._build_ui()
        self._refresh_ui()

    # ── UI Construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        """Build the full application layout."""
        # ── Header ────────────────────────────────────────────────────────────
        header = tk.Frame(self.root, bg=BG_DARK, pady=12)
        header.pack(fill="x")

        tk.Label(header, text="🔬  AI SURGICAL TRACKER", font=("Helvetica Neue", 18, "bold"),
                 bg=BG_DARK, fg=CYAN).pack(side="left", padx=20)
        tk.Label(header, text="MVP — Laptop Camera Edition", font=FONT_LABEL,
                 bg=BG_DARK, fg=FG_MUTED).pack(side="left")

        self._fps_label = tk.Label(header, text="FPS: --", font=FONT_MONO,
                                    bg=BG_DARK, fg=FG_MUTED)
        self._fps_label.pack(side="right", padx=20)

        # Separator
        tk.Frame(self.root, bg=BG_ACCENT, height=1).pack(fill="x")

        # ── Main content area ─────────────────────────────────────────────────
        content = tk.Frame(self.root, bg=BG_DARK)
        content.pack(fill="both", expand=True, padx=0, pady=0)

        # Video canvas (left)
        video_frame = tk.Frame(content, bg="#000000",
                                width=VIDEO_WIDTH, height=VIDEO_HEIGHT)
        video_frame.pack(side="left", padx=(0, 0))
        video_frame.pack_propagate(False)

        self._canvas = tk.Canvas(video_frame, width=VIDEO_WIDTH, height=VIDEO_HEIGHT,
                                  bg="#000000", highlightthickness=0)
        self._canvas.pack()
        self._canvas.create_text(VIDEO_WIDTH // 2, VIDEO_HEIGHT // 2,
                                  text="⏳  Starting camera...",
                                  fill=FG_MUTED, font=("Helvetica Neue", 14))

        # 3D Scene View (Middle)
        scene_frame = tk.Frame(content, bg=BG_DARK, width=SCENE_WIDTH, height=VIDEO_HEIGHT)
        scene_frame.pack(side="left", fill="y", padx=4)
        scene_frame.pack_propagate(False)
        self._pip_label = tk.Label(scene_frame, bg=BG_DARK)
        self._pip_label.pack(fill="both", expand=True)

        # Control panel (right)
        panel = tk.Frame(content, bg=BG_CARD, width=PANEL_WIDTH)
        panel.pack(side="right", fill="y", padx=0)
        panel.pack_propagate(False)
        self._build_panel(panel)

    def _build_panel(self, panel: tk.Frame):
        """Build the right control & metrics panel."""
        pad = {"padx": 16, "pady": 6}

        # ── Status indicator ──────────────────────────────────────────────────
        status_card = tk.Frame(panel, bg=BG_ACCENT, pady=10)
        status_card.pack(fill="x", **pad)

        tk.Label(status_card, text="STATUS", font=FONT_LABEL,
                 bg=BG_ACCENT, fg=FG_MUTED).pack()
        self._status_label = tk.Label(status_card, text="IDLE",
                                       font=FONT_BIG, bg=BG_ACCENT, fg=FG_MUTED)
        self._status_label.pack()

        # ── Metrics ───────────────────────────────────────────────────────────
        metrics_frame = tk.Frame(panel, bg=BG_CARD)
        metrics_frame.pack(fill="x", pady=(4, 0))

        self._dist_label   = self._metric_row(metrics_frame, "DISTANCE", "--", FG_WHITE)
        self._remain_label = self._metric_row(metrics_frame, "REMAINING", "--", YELLOW)
        self._angle_label  = self._metric_row(metrics_frame, "DEVIATION", "--", FG_WHITE)
        self._intensity_label = self._metric_row(metrics_frame, "INTENSITY (dB)", "--", CYAN)

        # ── dB Graph ───────────────────────────────────────────────────────────
        graph_frame = tk.Frame(panel, bg=BG_CARD)
        graph_frame.pack(fill="both", expand=True, padx=8, pady=8)

        # Create matplotlib figure for dB graph
        self.fig = Figure(figsize=(3.2, 1.8), dpi=60, facecolor=BG_CARD, edgecolor='none')
        self.ax = self.fig.add_subplot(111, facecolor=BG_DARK)
        self.ax.set_ylim(0, 120)  # Match sensor range (0-120 dB SPL)
        self.ax.set_xlim(0, self.max_history)
        self.ax.set_ylabel("dB SPL", fontsize=8, color=FG_MUTED)
        self.ax.set_xlabel("Time (frames)", fontsize=8, color=FG_MUTED)
        self.ax.tick_params(colors=FG_MUTED, labelsize=7)
        self.ax.grid(True, alpha=0.2, color=FG_MUTED)
        
        # Add threshold lines with reference levels
        self.ax.axhline(y=30, color='#4a4a4a', linestyle=':', linewidth=0.8, alpha=0.3, label='Silence (30dB)')
        self.ax.axhline(y=50, color=YELLOW, linestyle='--', linewidth=1, alpha=0.5, label='Warning (50dB)')
        self.ax.axhline(y=60, color=RED, linestyle='--', linewidth=1, alpha=0.5, label='Critical (60dB)')
        self.ax.axhline(y=85, color='#ff00ff', linestyle=':', linewidth=0.8, alpha=0.3, label='Loud (85dB)')
        
        self.line, = self.ax.plot([], [], color=CYAN, linewidth=2, label='Audio Level')
        self.ax.legend(fontsize=6, loc='upper left', framealpha=0.8)
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # ── Separator ─────────────────────────────────────────────────────────
        tk.Frame(panel, bg=BG_ACCENT, height=1).pack(fill="x", padx=16, pady=8)

        # ── Target Depth control ──────────────────────────────────────────────
        depth_frame = tk.Frame(panel, bg=BG_CARD)
        depth_frame.pack(fill="x", padx=16)

        tk.Label(depth_frame, text="TARGET DEPTH (cm)", font=FONT_LABEL,
                 bg=BG_CARD, fg=FG_MUTED).pack(anchor="w")
        self._depth_var = tk.DoubleVar(value=self.state.target_depth_cm)
        self._depth_display = tk.Label(depth_frame,
                                        text=f"{self.state.target_depth_cm:.1f} cm",
                                        font=FONT_VALUE, bg=BG_CARD, fg=CYAN)
        self._depth_display.pack()

        slider = ttk.Scale(depth_frame, from_=0.5, to=15.0,
                           variable=self._depth_var,
                           orient="horizontal", length=PANEL_WIDTH - 40,
                           command=self._on_depth_change)
        slider.pack(pady=(4, 8))

        # ── Deviation threshold info ───────────────────────────────────────────
        tk.Label(panel, text=f"Alert threshold: {DEVIATION_THRESHOLD_DEG:.0f}°",
                 font=FONT_LABEL, bg=BG_CARD, fg=FG_MUTED).pack(padx=16, anchor="w")

        # ── Separator ─────────────────────────────────────────────────────────
        tk.Frame(panel, bg=BG_ACCENT, height=1).pack(fill="x", padx=16, pady=8)

        # ── Buttons ───────────────────────────────────────────────────────────
        btn_frame = tk.Frame(panel, bg=BG_CARD)
        btn_frame.pack(fill="x", padx=16)

        self._start_btn = tk.Button(
            btn_frame, text="▶  START TRACKING",
            font=FONT_TITLE, bg=GREEN, fg="#ffffff",
            activebackground="#2ea043", activeforeground="#ffffff",
            relief="flat", bd=0, pady=10, cursor="hand2",
            command=self._toggle_tracking)
        self._start_btn.pack(fill="x", pady=(0, 8))

        self._screenshot_btn = tk.Button(
            btn_frame, text="📸  Screenshot",
            font=FONT_LABEL, bg=BG_ACCENT, fg=FG_WHITE,
            activebackground="#313740", activeforeground=FG_WHITE,
            relief="flat", bd=0, pady=8, cursor="hand2",
            command=self._take_screenshot)
        self._screenshot_btn.pack(fill="x", pady=(0, 4))

        tk.Button(btn_frame, text="✕  Quit",
                  font=FONT_LABEL, bg=BG_ACCENT, fg=RED,
                  activebackground="#313740", activeforeground=RED,
                  relief="flat", bd=0, pady=8, cursor="hand2",
                  command=self._quit).pack(fill="x")

        # ── Legend ────────────────────────────────────────────────────────────
        tk.Frame(panel, bg=BG_ACCENT, height=1).pack(fill="x", padx=16, pady=12)
        legend_frame = tk.Frame(panel, bg=BG_CARD)
        legend_frame.pack(padx=16, fill="x")
        tk.Label(legend_frame, text="LEGEND", font=FONT_LABEL,
                 bg=BG_CARD, fg=FG_MUTED).pack(anchor="w")
        tk.Label(legend_frame, text="●  Marker 1 = BONE TARGET",
                 font=("Helvetica Neue", 9), bg=BG_CARD, fg=CYAN).pack(anchor="w")
        tk.Label(legend_frame, text="●  Marker 2 = DRILL TOOL",
                 font=("Helvetica Neue", 9), bg=BG_CARD, fg=PURPLE).pack(anchor="w")
        tk.Label(legend_frame, text="—  Green line: ON TARGET",
                 font=("Helvetica Neue", 9), bg=BG_CARD, fg=GREEN).pack(anchor="w")
        tk.Label(legend_frame, text="—  Red line: DEVIATION ALERT",
                 font=("Helvetica Neue", 9), bg=BG_CARD, fg=RED).pack(anchor="w")

        # ── Instructions ──────────────────────────────────────────────────────
        tk.Frame(panel, bg=BG_ACCENT, height=1).pack(fill="x", padx=16, pady=8)
        tk.Label(panel, text="Place markers to begin.",
                 font=("Helvetica Neue", 9), bg=BG_CARD, fg=FG_MUTED,
                 justify="left").pack(padx=16, anchor="w")

    def _metric_row(self, parent: tk.Frame, label: str, value: str, color: str) -> tk.Label:
        """Create a labeled metric row and return the value label."""
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill="x", padx=16, pady=3)
        tk.Label(row, text=label, font=FONT_LABEL,
                 bg=BG_CARD, fg=FG_MUTED, width=11, anchor="w").pack(side="left")
        val_lbl = tk.Label(row, text=value, font=FONT_VALUE,
                            bg=BG_CARD, fg=color)
        val_lbl.pack(side="right")
        return val_lbl

    # ── Event handlers ─────────────────────────────────────────────────────────

    def _on_depth_change(self, val):
        depth = round(float(val) * 2) / 2  # snap to 0.5 cm
        self.state.target_depth_cm = depth
        self._depth_display.config(text=f"{depth:.1f} cm")

    def _toggle_tracking(self):
        if not self.state.tracking_active:
            # Start tracking thread if not running
            if self._tracking_thread is None or not self._tracking_thread.is_alive():
                self.state.running = True
                self._tracking_thread = threading.Thread(
                    target=start_tracking, args=(self.state, 0), daemon=True)
                self._tracking_thread.start()
            self.state.tracking_active = True
            self._start_btn.config(text="⏹  STOP TRACKING", bg=RED,
                                   activebackground="#da3633")
        else:
            self.state.tracking_active = False
            self._start_btn.config(text="▶  START TRACKING", bg=GREEN,
                                   activebackground="#2ea043")

    def _take_screenshot(self):
        if self.state.latest_frame is not None:
            screenshots_dir = os.path.join(os.path.dirname(__file__), "data", "screenshots")
            os.makedirs(screenshots_dir, exist_ok=True)
            ts = int(time.time())
            path = os.path.join(screenshots_dir, f"screenshot_{ts}.jpg")
            cv2.imwrite(path, self.state.latest_frame)
            messagebox.showinfo("Screenshot Saved", f"Saved to:\n{path}")
        else:
            messagebox.showwarning("No Frame", "No camera frame available yet.")

    def _quit(self):
        self.state.running = False
        self.state.tracking_active = False
        self._running = False
        time.sleep(0.2)
        self.root.destroy()

    # ── UI Refresh loop ────────────────────────────────────────────────────────

    def _refresh_ui(self):
        """Called every REFRESH_MS milliseconds to update the UI from state."""
        if not self._running:
            return

        # Update video feed
        frame = self.state.latest_frame
        if frame is not None:
            try:
                # Resize to fit canvas
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (VIDEO_WIDTH, VIDEO_HEIGHT))
                photo = ImageTk.PhotoImage(image=Image.fromarray(img))
                self._canvas.delete("all")
                self._canvas.create_image(0, 0, anchor="nw", image=photo)
                self._canvas._photo = photo  # prevent GC
            except Exception:
                pass

        # Update 3D scene (PiP frame)
        if hasattr(self.state, 'pip_frame') and self.state.pip_frame is not None:
            try:
                pimg_bgr = self.state.pip_frame
                pimg_rgb = cv2.cvtColor(pimg_bgr, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(image=Image.fromarray(pimg_rgb))
                self._pip_label.config(image=photo)
                self._pip_label._photo = photo
            except Exception:
                pass

        # Update metrics panel
        self._fps_label.config(text=f"FPS: {self.state.fps:.1f}")

        if self.state.tracking_lost and self.state.tracking_active:
            self._status_label.config(text="LOST ⚠", fg=RED)
        elif self.state.tracking_active:
            if self.state.distance_cm is not None:
                angle = self.state.angle_deg or 0
                if angle <= DEVIATION_THRESHOLD_DEG:
                    self._status_label.config(text="ON TARGET", fg=GREEN)
                else:
                    self._status_label.config(text="DEVIATION", fg=RED)
            else:
                self._status_label.config(text="SEARCHING…", fg=YELLOW)
        else:
            self._status_label.config(text="IDLE", fg=FG_MUTED)

        # Distance
        dist = self.state.distance_cm
        if dist is not None:
            self._dist_label.config(text=f"{dist:.1f} cm", fg=FG_WHITE)
            remaining = max(self.state.target_depth_cm - dist, 0.0)
            self._remain_label.config(text=f"{remaining:.1f} cm",
                                       fg=YELLOW if remaining > 0 else GREEN)
        else:
            self._dist_label.config(text="--", fg=FG_MUTED)
            self._remain_label.config(text="--", fg=FG_MUTED)

        # Deviation
        if self.state.angle_deg is not None:
            angle = self.state.angle_deg
            color = GREEN if angle <= DEVIATION_THRESHOLD_DEG else RED
            self._angle_label.config(text=f"{angle:.1f}°", fg=color)
        else:
            self._angle_label.config(text="--", fg=FG_MUTED)

        # Intensity (Sound/Vibration Level)
        intensity = self.sensor.get_current_intensity()
        intensity_color = RED if intensity > 60 else YELLOW if intensity > 50 else GREEN
        self._intensity_label.config(text=f"{intensity:.1f} dB", fg=intensity_color)

        # ── Update dB graph ────────────────────────────────────────────────────
        self.db_history.append(intensity)
        if len(self.db_history) > self.max_history:
            self.db_history.pop(0)
        
        # Update line graph
        x_data = list(range(len(self.db_history)))
        self.line.set_data(x_data, self.db_history)
        self.ax.set_xlim(max(0, len(self.db_history) - self.max_history), len(self.db_history))
        self.canvas.draw_idle()

        # Heat logic
        THRESHOLD = 80.0  # Decibel threshold for drilling detection
        if intensity > THRESHOLD and hasattr(self.state, 'tvec_drill_tip') and self.state.tvec_drill_tip is not None:
            # Find closest bone to drill tip
            closest_id = None
            min_dist = float('inf')
            for mid, bone in self.state.bones.items():
                dist = np.linalg.norm(self.state.tvec_drill_tip - bone['tvec'])
                if dist < min_dist:
                    min_dist = dist
                    closest_id = mid
            if closest_id and min_dist < 10.0:  # Within 10cm
                self.state.bones[closest_id]['heat'] = min(1.0, self.state.bones[closest_id]['heat'] + 0.3)

        # Decay heat for all bones
        for bone in self.state.bones.values():
            bone['heat'] = max(0.0, bone['heat'] - 0.02)

        self.root.after(REFRESH_MS, self._refresh_ui)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    # ── Warm up camera on main thread first (macOS requirement) ───────────────
    print("[*] Warming up camera (macOS AVFoundation init)...")
    cam_ok = _warm_up_camera(camera_index=0)
    if not cam_ok:
        import tkinter.messagebox as mb
        root_tmp = tk.Tk()
        root_tmp.withdraw()
        mb.showerror(
            "Camera Not Found",
            "Cannot access the camera.\n\n"
            "Please go to:\n"
            "  System Settings → Privacy & Security → Camera\n"
            "  → Enable access for Terminal (or your IDE)\n\n"
            "Then restart the app."
        )
        root_tmp.destroy()
        return

    root = tk.Tk()
    root.configure(bg=BG_DARK)

    # Center window on screen
    total_w = VIDEO_WIDTH + SCENE_WIDTH + PANEL_WIDTH + 8 # 8 for padding
    total_h = VIDEO_HEIGHT + 80  # header
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    x = (screen_w - total_w) // 2
    y = (screen_h - total_h) // 2
    root.geometry(f"{total_w}x{total_h}+{x}+{y}")

    app = SurgicalTrackerApp(root)

    def on_close():
        app._quit()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
