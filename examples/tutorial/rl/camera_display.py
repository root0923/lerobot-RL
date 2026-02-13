#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Real-time camera display with image capture functionality.

Example:

```shell
lerobot-realtime-display opencv
```
"""

import argparse
import logging
import time
from pathlib import Path
import threading
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Dict, List, Optional

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig

logger = logging.getLogger(__name__)

class RealtimeCameraDisplay:
    def __init__(self, output_dir: Path = Path("outputs/captured_images")):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Dictionary to store camera instances and their latest frames
        self.cameras: Dict[str, dict] = {}
        self.latest_frames: Dict[str, np.ndarray] = {}
        self.capture_requested = False
        
        # Setup matplotlib figure for displaying camera feeds
        self.fig = None
        self.axs = None
        self.is_running = False
        
    def add_camera(self, camera_id: str, camera_instance):
        """Add a camera to the display system."""
        self.cameras[camera_id] = {
            'instance': camera_instance,
            'last_update': time.time()
        }
        self.latest_frames[camera_id] = np.zeros((480, 640, 3), dtype=np.uint8)  # Placeholder
    
    def remove_camera(self, camera_id: str):
        """Remove a camera from the display system."""
        if camera_id in self.cameras:
            camera = self.cameras[camera_id]['instance']
            if hasattr(camera, 'disconnect') and camera.is_connected:
                camera.disconnect()
            del self.cameras[camera_id]
            if camera_id in self.latest_frames:
                del self.latest_frames[camera_id]
    
    def capture_frame(self, camera_id: str):
        """Request to capture a frame from a specific camera."""
        if camera_id in self.cameras:
            try:
                camera = self.cameras[camera_id]['instance']
                frame = camera.read()
                
                # Save the captured frame
                safe_id = str(camera_id).replace("/", "_").replace("\\", "_")
                filename = f"opencv_{safe_id}_{int(time.time())}.png"
                filepath = self.output_dir / filename
                
                # Convert to PIL Image and save
                img = Image.fromarray(frame, mode="RGB")
                img.save(str(filepath))
                
                logger.info(f"Captured image from camera {camera_id}: {filepath}")
                return True
            except Exception as e:
                logger.error(f"Failed to capture frame from camera {camera_id}: {e}")
                return False
        return False
    
    def capture_all_frames(self):
        """Request to capture frames from all cameras."""
        self.capture_requested = True
    
    def update_frames(self):
        """Update frames from all connected cameras."""
        for camera_id, cam_data in self.cameras.items():
            try:
                camera = cam_data['instance']
                if hasattr(camera, 'is_connected') and camera.is_connected:
                    frame = camera.read()
                    self.latest_frames[camera_id] = frame
                    cam_data['last_update'] = time.time()
            except Exception as e:
                logger.error(f"Error updating frame for camera {camera_id}: {e}")
    
    def start_display(self, refresh_rate: float = 30.0):
        """Start the real-time display."""
        num_cameras = len(self.cameras)
        if num_cameras == 0:
            logger.warning("No cameras added to display.")
            return
        
        # Calculate subplot layout
        cols = min(3, num_cameras)  # Max 3 columns
        rows = (num_cameras + cols - 1) // cols  # Calculate required rows
        
        # Create matplotlib figure
        self.fig, self.axs = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
        if num_cameras == 1:
            self.axs = [self.axs]
        elif num_cameras > 1:
            self.axs = self.axs.flatten()
        
        # Hide axes for unused subplots
        for i in range(num_cameras, len(self.axs)):
            self.axs[i].axis('off')
        
        # Set up the animation
        self.is_running = True
        ani = FuncAnimation(
            self.fig, 
            self._animate, 
            interval=1000.0/refresh_rate,  # Convert Hz to ms
            blit=False,
            cache_frame_data=False
        )
        
        # Add key press event to capture images
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_press)
        
        plt.tight_layout()
        plt.show()
    
    def _animate(self, frame_num):
        """Animation function called periodically to update the display."""
        if not self.is_running:
            return []
        
        # Update frames from cameras
        self.update_frames()
        
        # Capture frames if requested
        if self.capture_requested:
            for camera_id in self.cameras.keys():
                self.capture_frame(camera_id)
            self.capture_requested = False
        
        # Update the display for each camera
        for idx, (camera_id, frame) in enumerate(self.latest_frames.items()):
            if idx < len(self.axs):
                self.axs[idx].clear()
                self.axs[idx].imshow(frame)
                self.axs[idx].set_title(f'Camera: {camera_id}')
                self.axs[idx].axis('off')
        
        return []
    
    def _on_key_press(self, event):
        """Handle key press events."""
        if event.key == 'c':
            print("Capture key pressed. Capturing images from all cameras...")
            self.capture_all_frames()
        elif event.key == 'q':
            print("Quit key pressed. Stopping display...")
            self.stop_display()
    
    def stop_display(self):
        """Stop the real-time display."""
        self.is_running = False
        plt.close(self.fig)
        
        # Disconnect all cameras
        for camera_id, cam_data in self.cameras.items():
            camera = cam_data['instance']
            if hasattr(camera, 'disconnect') and camera.is_connected:
                camera.disconnect()


def find_and_connect_opencv_cameras(max_cameras: int = 10):
    """Find and connect to available OpenCV cameras."""
    cameras = []
    
    print("Searching for OpenCV cameras...")
    for i in range(max_cameras):
        try:
            config = OpenCVCameraConfig(index_or_path=i, color_mode=ColorMode.RGB)
            camera = OpenCVCamera(config)
            
            # Try to connect
            camera.connect(warmup=False)
            
            # Try to read a frame to verify it works
            frame = camera.read()
            print(f"Found OpenCV camera #{i}: {frame.shape}")
            
            cameras.append((str(i), camera))
        except Exception as e:
            # Camera at this index is not available
            print(f"No camera found at index {i}")
            continue
    
    print(f"Connected to {len(cameras)} OpenCV cameras")
    return cameras


def main():
    parser = argparse.ArgumentParser(description="Real-time camera display with capture functionality.")
    parser.add_argument(
        "camera_type",
        type=str,
        nargs="?",
        default="opencv",
        choices=["realsense", "opencv"],
        help="Specify camera type to use (e.g., 'realsense', 'opencv'). Default: opencv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="outputs/captured_images",
        help="Directory to save images. Default: outputs/captured_images",
    )
    parser.add_argument(
        "--refresh-rate",
        type=float,
        default=30.0,
        help="Display refresh rate in Hz. Default: 30.0",
    )
    args = parser.parse_args()
    
    print(f"Setting up real-time camera display for {args.camera_type} cameras...")
    
    # Create the display instance
    display = RealtimeCameraDisplay(output_dir=args.output_dir)
    
    # Find and connect to cameras based on type
    if args.camera_type == "opencv":
        available_cameras = find_and_connect_opencv_cameras()
        for camera_id, camera_instance in available_cameras:
            display.add_camera(camera_id, camera_instance)
    else:
        print(f"Camera type {args.camera_type} not yet implemented in real-time display")
        return
    
    if len(display.cameras) == 0:
        print("No cameras found. Exiting.")
        return
    
    print(f"Starting real-time display with {len(display.cameras)} cameras...")
    print("Press 'c' to capture images from all cameras")
    print("Press 'q' to quit")
    
    try:
        display.start_display(refresh_rate=args.refresh_rate)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Stopping...")
    finally:
        display.stop_display()
        print(f"Image capture finished. Images saved to {args.output_dir.absolute()}")


if __name__ == "__main__":
    main()