import os
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
from video_generator import generate_video_from_image

import pandas as pd
import asyncio
import sys
import re
import textwrap
import pyttsx3

# -------------------- TEXT CLEANING --------------------
def clean_text(text):
    return re.sub(r'[^\x00-\x7F]+', '', text).strip()

# -------------------- OFFLINE TTS --------------------
def offline_tts(text, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    engine = pyttsx3.init()
    engine.setProperty('rate', 160)
    engine.setProperty('volume', 1.0)
    engine.save_to_file(text, output_path)
    engine.runAndWait()
    engine.stop()

# -------------------- DATASET --------------------
class ImageCaptioningDataset:
    def __init__(self, image_dir, annotations_file, processor):
        self.image_dir = image_dir
        self.processor = processor
        self.annotations = pd.read_csv(annotations_file)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.annotations.iloc[idx]['image_name'])
        image = Image.open(img_path).convert("RGB")
        encoding = self.processor(images=image, return_tensors="pt")
        encoding = {k: v.squeeze() for k, v in encoding.items()}
        return encoding, self.annotations.iloc[idx]['image_name']

# -------------------- BATCH CAPTION + AUDIO --------------------
async def process_dataset(image_dir, annotations_file, output_csv, output_audio_dir, processor, model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    dataset = ImageCaptioningDataset(image_dir, annotations_file, processor)
    results = []

    for idx in range(len(dataset)):
        encoding, filename = dataset[idx]
        inputs = {k: v.unsqueeze(0).to(device) for k, v in encoding.items()}

        with torch.no_grad():
            output_ids = model.generate(**inputs, num_beams=5, max_length=30)

        caption = clean_text(processor.decode(output_ids[0], skip_special_tokens=True))

        audio_path = os.path.join(
            output_audio_dir,
            os.path.splitext(os.path.basename(filename))[0] + ".wav"
        )

        offline_tts(caption, audio_path)

        print(f"[✔] {filename}")
        print(f"    Caption: {caption}")

        results.append({
            "image_name": filename,
            "caption": caption,
            "audio_file": audio_path
        })

    pd.DataFrame(results).to_csv(output_csv, index=False)
    print("\n Captions saved to:", output_csv)
    print(" Audio saved in:", output_audio_dir)

# -------------------- STORY GENERATOR --------------------
def generate_realistic_story(caption):
    caption = caption.lower()
    story = []

    story.append(f"The image depicts {caption}, giving a clear understanding of the main scene.")

    if any(w in caption for w in ["park", "road", "street", "field", "bench", "tree", "outdoor"]):
        story.append(
            "The surroundings appear to be outdoors, with open space and natural elements contributing to a calm atmosphere."
        )
    elif any(w in caption for w in ["room", "office", "kitchen", "table", "indoor"]):
        story.append(
            "The scene seems to be set indoors, with a structured and enclosed environment."
        )
    else:
        story.append(
            "The environment is neutral and does not clearly indicate whether the scene is indoors or outdoors."
        )

    if any(w in caption for w in ["man", "woman", "person", "people", "child", "children"]):
        story.append(
            "The individual present in the image appears relaxed and naturally engaged with the surroundings."
        )

    if any(w in caption for w in ["sitting", "standing", "walking", "playing", "running"]):
        story.append(
            "The action being performed suggests a casual and unhurried moment, reflecting everyday human activity."
        )

    story.append(
        "This moment could represent a brief pause in daily life, where nothing extraordinary is happening, yet the scene feels meaningful."
    )

    story.append(
        "The overall mood of the image feels peaceful and balanced, without any sense of urgency or tension."
    )

    story.append(
        "Such scenes are commonly observed in real life, making the image relatable and easy to connect with."
    )

    story.append(
        "Overall, the image captures a realistic snapshot of a simple moment, highlighting the beauty found in ordinary situations."
    )

    return " ".join(story)

# -------------------- SINGLE IMAGE STORY MODE --------------------
async def generate_story(image_path, processor, model):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(**inputs, num_beams=5, max_length=30)

    caption = clean_text(processor.decode(output[0], skip_special_tokens=True))

    print("\nCaption:")
    print("•", caption)

    story = textwrap.fill(generate_realistic_story(caption), width=90)

    # Save story
    with open("story.txt", "w", encoding="utf-8") as f:
        f.write(story)

    # Generate audio
    audio_path = "offline_audio/story.wav"
    offline_tts(story, audio_path)

    # Generate video 
    video_path = generate_video_from_image(
        image_path=image_path,
        audio_path=audio_path
    )

    print("\n Story saved to story.txt")
    print(" Story audio saved to offline_audio/story.wav")
    print(" Story video saved to:", video_path)

# -------------------- MAIN --------------------
if __name__ == "__main__":

    processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base",
        local_files_only=True
    )

    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base",
        local_files_only=True
    )

    if len(sys.argv) > 1:
        asyncio.run(generate_story(sys.argv[1], processor, model))
    else:
        asyncio.run(
            process_dataset(
                image_dir="images",
                annotations_file="annotations.csv",
                output_csv="captions.csv",
                output_audio_dir="offline_audio",
                processor=processor,
                model=model
            )
        )
