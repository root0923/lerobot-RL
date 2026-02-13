#!/usr/bin/env python

"""
Headless camera snapshot tool.
Captures images from all available OpenCV cameras and saves them to disk.
Suitable for servers without a display (X11).

Usage:
    python examples/tutorial/rl/camera_snapshot.py
"""

import argparse
import logging
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def capture_snapshots(output_dir: Path, max_cameras: int = 10):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving snapshots to: {output_dir.absolute()}")
    
    found_count = 0
    
    logger.info("Scanning for cameras...")
    for i in range(max_cameras):
        camera = None
        try:
            # Initialize camera
            config = OpenCVCameraConfig(index_or_path=i, color_mode=ColorMode.RGB)
            camera = OpenCVCamera(config)
            
            # Connect
            camera.connect(warmup=True) # Warmup is good for auto-exposure
            
            # Capture frame
            frame = camera.read()
            
            if frame is not None and frame.size > 0:
                # Save image
                timestamp = int(time.time())
                filename = f"camera_{i}_snapshot_{timestamp}.png"
                filepath = output_dir / filename
                
                img = Image.fromarray(frame)
                img.save(filepath)
                
                logger.info(f"✅ Camera {i}: Captured {frame.shape} -> {filename}")
                found_count += 1
            else:
                logger.warning(f"⚠️ Camera {i}: Connected but returned empty frame.")
                
        except Exception as e:
            # Usually means camera index doesn't exist or is busy
            # We don't print full stack trace to keep logs clean for non-existent cameras
            pass
        finally:
            # Always disconnect to free resources
            if camera and camera.is_connected:
                camera.disconnect()
                
    if found_count == 0:
        logger.warning("❌ No cameras found or captured.")
    else:
        logger.info(f"🎉 Successfully captured {found_count} images.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture snapshots from all available cameras (Headless).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="outputs/camera_snapshots",
        help="Directory to save images. Default: outputs/camera_snapshots",
    )
    args = parser.parse_args()
    
    capture_snapshots(args.output_dir)
