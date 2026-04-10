"""
Phase 1 - Step 2: Generate ArUco Markers
Generates printable ArUco marker images for the surgical tracking MVP.
- Marker ID 1: Represents the BONE TARGET
- Marker ID 2: Represents the DRILL TOOL
"""

import cv2
import numpy as np
import os
import sys

# Allow running as: python tools/generate_aruco.py from project root
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Directory to save markers
OUTPUT_DIR = os.path.join(_ROOT, "data", "aruco_markers")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Use DICT_4X4_50 - good balance of reliability and simplicity
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Marker size in pixels (for printing at ~200 DPI, this is roughly 5cm)
MARKER_SIZE_PX = 400

# White border around the marker in pixels
BORDER_PX = 40

# Markers to generate: {id: label}
MARKERS = {
    1: "BONE TARGET 1",
    4: "BONE TARGET 2",
    5: "BONE TARGET 3",
    2: "DRILL LEFT",
    3: "DRILL RIGHT",
}


def generate_marker(marker_id: int, label: str):
    """Generate a single ArUco marker with a label and save it as PNG."""
    # Generate the raw marker image
    marker_img = cv2.aruco.generateImageMarker(ARUCO_DICT, marker_id, MARKER_SIZE_PX)

    # Create canvas with white border
    canvas_size = MARKER_SIZE_PX + 2 * BORDER_PX + 60  # extra 60px for text
    canvas = np.ones((canvas_size, canvas_size), dtype=np.uint8) * 255

    # Paste marker onto canvas
    canvas[BORDER_PX:BORDER_PX + MARKER_SIZE_PX, BORDER_PX:BORDER_PX + MARKER_SIZE_PX] = marker_img

    # Add text label below the marker
    text = f"ID:{marker_id} - {label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (canvas_size - text_size[0]) // 2
    text_y = BORDER_PX + MARKER_SIZE_PX + 35
    cv2.putText(canvas, text, (text_x, text_y), font, font_scale, 0, thickness, cv2.LINE_AA)

    # Save as PNG
    filename = os.path.join(OUTPUT_DIR, f"marker_id{marker_id}_{label.replace(' ', '_').lower()}.png")
    cv2.imwrite(filename, canvas)
    print(f"[✓] Saved: {filename}")
    return filename


def main():
    print("=" * 60)
    print("  ArUco Marker Generator - AI Surgical Tracking MVP")
    print("=" * 60)
    print(f"Dictionary : DICT_4X4_50")
    print(f"Marker size: {MARKER_SIZE_PX}px ({MARKER_SIZE_PX / 200 * 2.54:.1f} cm at 200 DPI)")
    print(f"Output dir : {OUTPUT_DIR}")
    print()

    saved_files = []
    for marker_id, label in MARKERS.items():
        saved_files.append(generate_marker(marker_id, label))

    print()
    print("=" * 60)
    print("NEXT STEPS:")
    print("  1. Print the generated PNG files at actual size (100%)")
    print("  2. Measure the printed black square — record its size in cm")
    print("  3. Update MARKER_SIZE_CM in core/tracker.py accordingly")
    print("  4. Stick Marker IDs 1, 4, 5 on the 'bone' objects")
    print("  5. Stick Marker ID 2 on the Left side of the drill")
    print("  6. Stick Marker ID 3 on the Right side of the drill")
    print("=" * 60)

    # Open generated files in macOS Preview (non-blocking)
    import subprocess, platform
    print("\nOpening markers in your default image viewer...")
    for path in saved_files:
        if platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        elif platform.system() == "Linux":
            subprocess.Popen(["xdg-open", path])
        else:
            print(f"  → Open manually: {path}")
    print("Done! Files saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
