"""
Phase 1 - Step 3: Camera Calibration
Captures chessboard frames from the webcam and computes:
  - camera_matrix   (intrinsic parameters)
  - dist_coefficients (lens distortion)
Results are saved to calibration_data.npz for use by track_markers.py.

HOW TO USE:
  1. Print the chessboard at: https://docs.opencv.org/4.x/pattern.png
     (or use any 9x6 inner-corners chessboard pattern)
  2. Run this script: python calibrate_camera.py
  3. Follow the on-screen instructions
"""

import cv2
import numpy as np
import os
import sys
import time

# Allow running as: python tools/calibrate_camera.py from project root
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ── Configuration ──────────────────────────────────────────────────────────────
CHESSBOARD_SIZE = (9, 6)          # Inner corners (cols, rows)
SQUARE_SIZE_CM = 2.5              # Physical size of each chessboard square in cm
MIN_CALIBRATION_FRAMES = 15       # Minimum frames required before calibrating
CAPTURE_INTERVAL_SEC = 1.5        # Auto-capture one frame every N seconds
OUTPUT_FILE = os.path.join(_ROOT, "calibration_data.npz")
CALIBRATION_IMAGES_DIR = os.path.join(_ROOT, "data", "calibration_images")
os.makedirs(CALIBRATION_IMAGES_DIR, exist_ok=True)

# Criteria for corner sub-pixel refinement
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# ── Prepare object points (0,0,0), (1,0,0), ..., (8,5,0) ──────────────────────
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE_CM  # Scale to real-world units (cm)


def calibrate():
    obj_points = []   # 3D points in real world
    img_points = []   # 2D points in image plane
    frame_count = 0
    last_capture_time = 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[✗] Cannot open webcam. Check camera index.")
        return

    print("=" * 60)
    print("  Camera Calibration - AI Surgical Tracking MVP")
    print("=" * 60)
    print(f"Hold the printed chessboard ({CHESSBOARD_SIZE[0]}×{CHESSBOARD_SIZE[1]} inner corners)")
    print("Move it slowly to different angles and distances.")
    print(f"A frame is captured automatically every {CAPTURE_INTERVAL_SEC}s when detected.")
    print(f"Need at least {MIN_CALIBRATION_FRAMES} frames.")
    print("Press 'C' to force capture | 'Q' to finish & calibrate | 'ESC' to quit")
    print("=" * 60)

    img_shape = None
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[✗] Failed to read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape[::-1]

        found, corners = cv2.findChessboardCorners(
            gray, CHESSBOARD_SIZE,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        now = time.time()
        overlay = frame.copy()

        if found:
            # Refine corners
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)

            # Draw chessboard
            cv2.drawChessboardCorners(overlay, CHESSBOARD_SIZE, corners_refined, found)

            # Auto-capture
            if now - last_capture_time >= CAPTURE_INTERVAL_SEC:
                obj_points.append(objp)
                img_points.append(corners_refined)
                frame_count += 1
                last_capture_time = now
                # Save calibration image
                img_path = os.path.join(CALIBRATION_IMAGES_DIR, f"calib_{frame_count:03d}.jpg")
                cv2.imwrite(img_path, frame)
                print(f"  [✓] Captured frame {frame_count}/{MIN_CALIBRATION_FRAMES}")

            status_color = (0, 255, 0)
            status_text = f"DETECTED | Frames: {frame_count}"
        else:
            status_color = (0, 100, 255)
            status_text = f"NOT DETECTED | Frames: {frame_count}"

        # HUD
        cv2.putText(overlay, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(overlay, "Q=Calibrate | ESC=Quit | C=Force Capture", (10, overlay.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if frame_count >= MIN_CALIBRATION_FRAMES:
            cv2.putText(overlay, "Ready! Press Q to calibrate", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Camera Calibration", overlay)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:   # ESC
            print("[!] Calibration aborted.")
            break
        elif key == ord('c') and found:
            obj_points.append(objp)
            img_points.append(corners_refined)
            frame_count += 1
            last_capture_time = now
            print(f"  [✓] Manual capture — frame {frame_count}")
        elif key == ord('q'):
            if frame_count < MIN_CALIBRATION_FRAMES:
                print(f"[!] Need at least {MIN_CALIBRATION_FRAMES} frames. Have {frame_count}. Keep going!")
            else:
                break

    cap.release()
    cv2.destroyAllWindows()

    if frame_count < MIN_CALIBRATION_FRAMES:
        print(f"[✗] Not enough frames ({frame_count}). Calibration aborted.")
        return

    # ── Run calibration ──────────────────────────────────────────────────────
    print(f"\nRunning calibration on {frame_count} frames...")
    ret, camera_matrix, dist_coefficients, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_shape, None, None
    )

    # Compute reprojection error
    total_error = 0
    for i in range(len(obj_points)):
        img_points2, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coefficients)
        error = cv2.norm(img_points[i], img_points2, cv2.NORM_L2) / len(img_points2)
        total_error += error
    mean_error = total_error / len(obj_points)

    # Save results
    np.savez(OUTPUT_FILE,
             camera_matrix=camera_matrix,
             dist_coefficients=dist_coefficients)

    print("\n" + "=" * 60)
    print("  CALIBRATION COMPLETE")
    print("=" * 60)
    print(f"  RMS reprojection error : {ret:.4f} px")
    print(f"  Mean reprojection error: {mean_error:.4f} px")
    print(f"  Camera matrix:\n{camera_matrix}")
    print(f"  Distortion coefficients: {dist_coefficients.ravel()}")
    print(f"\n  [✓] Saved to: {OUTPUT_FILE}")
    if ret < 1.0:
        print("  [✓] Reprojection error < 1px → EXCELLENT calibration!")
    elif ret < 2.0:
        print("  [~] Reprojection error < 2px → GOOD calibration")
    else:
        print("  [!] Reprojection error > 2px → Consider recalibrating with more varied frames")
    print("=" * 60)


if __name__ == "__main__":
    calibrate()
