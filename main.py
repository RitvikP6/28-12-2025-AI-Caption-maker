import os
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image

# -------------------------------------------------
# Ask HF key only if not already set
# -------------------------------------------------
if "HF_API_KEY" not in os.environ:
    os.environ["HF_API_KEY"] = input("🔑 Enter Hugging Face API Key: ").strip()

# -------------------------------------------------
# Small caption model
# -------------------------------------------------
MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"

print("⏳ Loading small caption model...")

model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
processor = ViTImageProcessor.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model.to("cpu")   # force CPU

# -------------------------------------------------
# Caption function
# -------------------------------------------------
def caption_image(image_path="test.jpg"):
    image = Image.open(image_path).convert("RGB")

    pixel_values = processor(image, return_tensors="pt").pixel_values

    with torch.no_grad():
        output_ids = model.generate(pixel_values, max_length=15)

    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print("\n🖼 Image:", image_path)
    print("📝 Caption:", caption)

# -------------------------------------------------
# Run
# -------------------------------------------------
if __name__ == "__main__":
    caption_image("test.jpg")
