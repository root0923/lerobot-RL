
import urllib.request
import os

url = "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101/so101_new_calib.urdf"
output_dir = "SO101"
output_file = os.path.join(output_dir, "so101_new_calib.urdf")

os.makedirs(output_dir, exist_ok=True)

print(f"Downloading {url} to {output_file}...")
try:
    with urllib.request.urlopen(url, timeout=10) as response, open(output_file, 'wb') as out_file:
        data = response.read()
        out_file.write(data)
    print("Download successful!")
    print(f"File size: {os.path.getsize(output_file)} bytes")
except Exception as e:
    print(f"Download failed: {e}")
