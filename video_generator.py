import os
from PIL import Image
import numpy as np
from moviepy import ImageSequenceClip, AudioFileClip

def generate_video_from_image(image_path, audio_path, output_video="videos/output_video.mp4"):
    os.makedirs("videos", exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    frames = []

    # Smooth zoom-in effect
    for i in range(30):
        zoom = 1 + i * 0.01
        new_w, new_h = int(width * zoom), int(height * zoom)
        resized = img.resize((new_w, new_h))

        left = (new_w - width) // 2
        top = (new_h - height) // 2
        frame = resized.crop((left, top, left + width, top + height))

        frames.append(np.array(frame))

    clip = ImageSequenceClip(frames, fps=10)

    if os.path.exists(audio_path):
        audio = AudioFileClip(audio_path)
        clip = clip.with_audio(audio)   # ✅ MoviePy 2.x fix

    clip.write_videofile(output_video, codec="libx264")
    return output_video
