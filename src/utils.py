"""
Utility functions for the ASL project.
"""
import os

def find_video(video_id, video_dirs):
    """Find video file in the provided directories"""
    for directory in video_dirs:
        video_path = os.path.join(directory, f"{video_id}.mp4")
        if os.path.exists(video_path):
            return video_path
    return None