import os
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image
import torch

if "HF_API_KEY" not in os.environ:
    os.environ["HF_API_KEY"] = input("🔑 Enter your Hugging Face API Key: ").strip()

MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"
print("⏳ Loading model... (first time may take a while)")

model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
processor = ViTImageProcessor.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def caption_single_image(image_path="test.jpg"):
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"❌ Could not open image: {e}")
        return

    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    output_ids = model.generate(pixel_values, max_length=16)
    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print("\n🖼 Image:", image_path)
    print("📝 Caption:", caption)

def main():
    caption_single_image("test.jpg")

if __name__ == "__main__":
    main()