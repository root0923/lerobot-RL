import os
import urllib.request

# Base URL for the raw files on GitHub
base_url = "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101/assets/"

# The directory where the URDF expects the meshes to be
# Based on the error: "Mesh assets/base_motor_holder_so101_v1.stl could not be found."
# It seems it expects an 'assets' folder in the current working directory or relative to the URDF.
# Let's create it in 'SO101/assets' since the URDF is in 'SO101/' and likely references 'assets/...'
target_dir = "SO101/assets"

# List of STL files referenced in the SO101 URDF
files = [
    "base_motor_holder_so101_v1.stl",
    "base_so101_v2.stl",
    "sts3215_03a_v1.stl",
    "waveshare_mounting_plate_so101_v2.stl",
    "motor_holder_so101_base_v1.stl",
    "rotation_pitch_so101_v1.stl",
    "upper_arm_so101_v1.stl",
    "under_arm_so101_v1.stl",
    "motor_holder_so101_wrist_v1.stl",
    "sts3215_03a_no_horn_v1.stl",
    "wrist_roll_pitch_so101_v2.stl",
    "wrist_roll_follower_so101_v1.stl",
    "moving_jaw_so101_v1.stl"
]

# Ensure the directory exists
os.makedirs(target_dir, exist_ok=True)
print(f"Created directory: {target_dir}")

print("Starting download of STL mesh files...")

for file_name in files:
    url = base_url + file_name
    file_path = os.path.join(target_dir, file_name)
    
    if os.path.exists(file_path):
        print(f"Skipping {file_name} (already exists)")
        continue
        
    try:
        print(f"Downloading: {file_name} ...")
        urllib.request.urlretrieve(url, file_path)
        print(f"  -> Saved to {file_path}")
    except Exception as e:
        print(f"  [ERROR] Failed to download {file_name}: {e}")

print("\nDownload complete!")
