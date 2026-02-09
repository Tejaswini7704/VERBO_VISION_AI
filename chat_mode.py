import warnings
warnings.filterwarnings("ignore")

import torch
from PIL import Image
from ultralytics import YOLO
import pyttsx3
import re, string

# ------------------ OFFLINE TTS ------------------
engine = pyttsx3.init()
engine.setProperty("rate", 150)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ------------------ OBJECT NORMALIZATION ------------------
object_map = {
    "people": "person", "persons": "person", "person": "person",
    "man": "person", "woman": "person",
    "men": "person", "women": "person",
    "child": "person", "children": "person",
    "dog": "dog", "dogs": "dog",
    "cat": "cat", "cats": "cat",
    "car": "car", "cars": "car",
    "bicycle": "bicycle", "bicycles": "bicycle",
    "bike": "bicycle", "bikes": "bicycle"
}

# ------------------ CHAT FUNCTION ------------------
def start_chat(image_path):

    device = "GPU" if torch.cuda.is_available() else "CPU"
    print("Using device:", device)

    # ✅ YOLO ONLY (100% OFFLINE)
    yolo = YOLO("yolov8n.pt")

    image = Image.open(image_path).convert("RGB")

    # -------- OBJECT DETECTION --------
    results = yolo(image_path, conf=0.35, verbose=False)
    detected = {}

    for cls in results[0].boxes.cls.tolist():
        name = results[0].names[int(cls)]
        detected[name] = detected.get(name, 0) + 1

    speak("Offline image chat ready")
    print("\n--- OFFLINE IMAGE CHAT MODE ---")
    print("Type 'exit' to quit\n")

    while True:
        q = input("You: ").strip().lower()
        if q == "exit":
            speak("Goodbye")
            break

        answer = ""

        # 1️⃣ OBJECT LIST
        if re.search(r"what objects|which objects|objects in|what is in", q):
            if detected:
                answer = "I can see " + ", ".join(
                    f"{v} {k}" for k, v in detected.items()
                )
            else:
                answer = "I do not see any recognizable objects."

        # 2️⃣ COUNTING
        elif re.search(r"how many|number of|count", q):
            words = q.translate(str.maketrans("", "", string.punctuation)).split()
            found = False

            for w in words:
                if w in object_map:
                    obj = object_map[w]
                    if obj in detected:
                        answer = f"There are {detected[obj]} {obj}(s) in the image."
                        found = True
                        break

            if not found:
                answer = "I cannot find that object in the image."

        # 3️⃣ YES / NO
        elif re.search(r"is there|do you see", q):
            found = False
            for w in q.split():
                if w in object_map:
                    obj = object_map[w]
                    if obj in detected:
                        answer = f"Yes, there is a {obj} in the image."
                        found = True
                        break
            if not found:
                answer = "No, I do not see that object in the image."

        # 4️⃣ INDOOR / OUTDOOR (RULE-BASED)
        elif "indoor" in q or "outdoor" in q:
            if "car" in detected or "bicycle" in detected:
                answer = "This looks like an outdoor scene."
            else:
                answer = "This looks like an indoor scene."

        # 5️⃣ DESCRIBE IMAGE (SAFE DESCRIPTION)
        elif "describe" in q or "what is happening" in q:
            if detected:
                answer = "The image contains " + ", ".join(
                    f"{v} {k}" for k, v in detected.items()
                )
            else:
                answer = "I cannot clearly describe the image."

        else:
            answer = "I can answer object, counting, yes or no, and scene related questions."

        print("AI:", answer)
        speak(answer)

# ------------------ RUN ------------------
if __name__ == "__main__":
    start_chat(
        r"E:\caption generator\images\flickr8k\images\44129946_9eeb385d77.jpg"
    )
