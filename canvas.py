# @title 🎨 AI Sketch-to-Object Generator (Fixed Version)
# 1. SETUP: Install libraries (Takes ~2 mins)
import os
import subprocess

print("⏳ Initializing environment and installing AI libraries...")
# Using specific versions to avoid deprecation warnings
libraries = ["diffusers", "transformers", "accelerate", "torch", "torchvision", "gradio", "opencv-python", "ftfy"]
subprocess.run(["pip", "install", "-q"] + libraries)

import torch
import cv2
import numpy as np
import gradio as gr
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from diffusers import StableDiffusionImg2ImgPipeline

# 2. MODEL LOADING
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"✅ Using Device: {device.upper()}")

# We load models globally so they stay in memory while the cell is running
print("🧠 Loading Recognition Model (CLIP)...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("🎨 Loading Generation Model (Stable Diffusion)...")
# Load with float16 for speed/memory efficiency on Colab T4 GPU
dtype = torch.float16 if device == "cuda" else torch.float32
sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype
).to(device)

if device == "cuda":
    sd_pipe.enable_attention_slicing()

# 3. CORE LOGIC
def process_and_generate(input_img, hint, strength):
    if input_img is None:
        return None, "Please provide a sketch!", None

    # --- Step A: Pre-processing --- Pre-processing the system that you draw.
    # Gradio's Sketchpad returns a dict with 'composite', 'layers', and 'background.'
    if isinstance(input_img, dict):
        raw_img = np.array(input_img['composite'].convert("RGB"))
    else:
        raw_img = np.array(input_img.convert("RGB"))

    # Convert to grayscale and enhance edges
    gray = cv2.cvtColor(raw_img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Invert to get White background, Black lines
    processed_sketch = cv2.bitwise_not(edges)
    processed_pil = Image.fromarray(cv2.cvtColor(processed_sketch, cv2.COLOR_GRAY2RGB))

    # --- Step B: Recognition --- this code here is for the recognition of the drawing that you made
    labels = ["car", "house", "cat", "dog", "tree", "flower", "airplane", "bicycle", "guitar", "shoe"]
    prompts = [f"a sketch of a {l}" for l in labels]

    inputs = clip_processor(text=prompts, images=processed_pil, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        outputs = clip_model(**inputs)

    probs = outputs.logits_per_image.softmax(dim=1)
    label_idx = probs.argmax().item()
    detected_obj = labels[label_idx]
    conf = probs[0][label_idx].item()

    # --- Step C: Realistic Generation ---
    full_prompt = f"A photo of a realistic {hint} {detected_obj}, high detail, 8k, photorealistic"
    neg_prompt = "cartoon, drawing, anime, sketch, text, watermark, blurry, low quality"

    input_for_sd = processed_pil.resize((512, 512))

    with torch.autocast(device) if device == "cuda" else torch.no_grad():
        final_output = sd_pipe(
            prompt=full_prompt,
            image=input_for_sd,
            strength=strength,
            guidance_scale=8.0,
            negative_prompt=neg_prompt
        ).images[0]

    return processed_pil, f"I see a {detected_obj.upper()} ({conf*100:.1f}% confidence)", final_output

# 4. USER INTERFACE
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎨 AI Sketch-to-Object Generator")
    gr.Markdown("1. Draw in the box. 2. Add a hint. 3. Click Generate!")

    with gr.Row():
        with gr.Column():
            input_data = gr.Sketchpad(label="Draw your object here", type="pil")
            hint_text = gr.Textbox(label="Style Hint", placeholder="e.g. Red sports, futuristic, wooden...")
            strength_slider = gr.Slider(0.1, 1.0, value=0.7, label="AI Creativity (Strength)")
            btn = gr.Button("🚀 Generate Object", variant="primary")

        with gr.Column():
            rec_label = gr.Label(label="AI Recognition Result")
            sketch_preview = gr.Image(label="Processed Sketch (What AI sees)")
            result_preview = gr.Image(label="Final Realistic Result")

    btn.click(
        fn=process_and_generate,
        inputs=[input_data, hint_text, strength_slider],
        outputs=[sketch_preview, rec_label, result_preview]
    )

print("🚀 Launching Interface...")
demo.launch(share=True, debug=True)
