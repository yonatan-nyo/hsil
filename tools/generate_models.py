"""
Script to generate primitive 3D low-poly models (.obj) for the Surgical Tracker.
Creates:
  - data/models/bone.obj  (A rectangular block with a target mark)
  - data/models/drill.obj (A surgical drill / pen shape: cylinder + cone tip)
"""

import os
import math

def write_obj(filename, vertices, faces):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w') as f:
        for v in vertices:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for face in faces:
            # OBJ uses 1-based indexing
            f_str = " ".join([str(idx + 1) for idx in face])
            f.write(f"f {f_str}\n")
    print(f"[✓] Generated {filename} (V: {len(vertices)}, F: {len(faces)})")

def generate_drill_obj(filename):
    """
    Drill: Tip is at origin (0,0,0). Body extends along the +Y axis.
    """
    vertices = []
    faces = []
    
    radius = 0.8
    tip_length = 2.5
    shaft_length = 12.0
    segments = 12  # Low poly
    
    # Vertex 0: Drill tip
    vertices.append([0.0, 0.0, 0.0])
    
    # Vertices for the base of the cone (y = tip_length)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        vertices.append([radius * math.cos(angle), tip_length, radius * math.sin(angle)])
        
    # Vertices for the top of the shaft (y = tip_length + shaft_length)
    for i in range(segments):
        angle = 2.0 * math.pi * i / segments
        vertices.append([radius * math.cos(angle), tip_length + shaft_length, radius * math.sin(angle)])
        
    # Faces: Cone tip
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append([0, i + 1, nxt + 1])
        
    # Faces: Shaft (quads broken into triangles/quads)
    # Actually, OBJ supports quads.
    for i in range(segments):
        nxt = (i + 1) % segments
        # bottom-left, top-left, top-right, bottom-right
        # i.e., base_current, shaft_current, shaft_next, base_next
        faces.append([
            i + 1,
            i + 1 + segments,
            nxt + 1 + segments,
            nxt + 1
        ])
        
    # Top cap
    top_center_idx = len(vertices)
    vertices.append([0.0, tip_length + shaft_length, 0.0])
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append([top_center_idx, nxt + 1 + segments, i + 1 + segments])
        
    write_obj(filename, vertices, faces)

def generate_bone_obj(filename):
    """
    Bone: A rectangular block simulating a vertebrae or flat tissue patch.
    Surface is at Y=0. Extends downward into -Y.
    """
    # Simply a cube, Width 8cm x Depth 8cm x Thickness 3cm
    hx, hz, th = 4.0, 4.0, 3.0
    
    vertices = [
        # Top surface (Y=0)
        [-hx, 0.0, -hz], [ hx, 0.0, -hz], [ hx, 0.0,  hz], [-hx, 0.0,  hz],
        # Bottom surface (Y=-th)
        [-hx, -th, -hz], [ hx, -th, -hz], [ hx, -th,  hz], [-hx, -th,  hz]
    ]
    
    faces = [
        [0, 1, 2, 3], # Top
        [7, 6, 5, 4], # Bottom
        [0, 4, 5, 1], # Front
        [1, 5, 6, 2], # Right
        [2, 6, 7, 3], # Back
        [3, 7, 4, 0]  # Left
    ]
    
    write_obj(filename, vertices, faces)

if __name__ == "__main__":
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(_root, "data", "models")
    os.makedirs(models_dir, exist_ok=True)
    
    generate_drill_obj(os.path.join(models_dir, "drill.obj"))
    generate_bone_obj(os.path.join(models_dir, "bone.obj"))
    print("Models generation complete!")
