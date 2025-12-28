import os
import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
from PIL import Image

# -------------------------------------------------
# Ask for Hugging Face API Key (if not already set)
# -------------------------------------------------
if "HF_API_KEY" not in os.environ:
    os.environ["HF_API_KEY"] = input("🔑 Enter your Hugging Face API Key: ").strip()

# -------------------------------------------------
# Model ID
# -------------------------------------------------
MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"

# -------------------------------------------------
# Load model, processor, tokenizer
# -------------------------------------------------
print("⏳ Loading model (first run may take a while)...")

model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
processor = ViTImageProcessor.from_pretrained(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# -------------------------------------------------
# Device selection (GPU / CPU)
# -------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

print(f"✅ Using device: {device}")

# -------------------------------------------------
# Image captioning function
# -------------------------------------------------
def generate_caption(image_path):
    """
    Generates a caption for a given image file
    """
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    # Generate caption IDs
    output_ids = model.generate(
        pixel_values,
        max_length=20,
        num_beams=4
    )

    # Decode caption
    caption = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    )

    return caption

# -------------------------------------------------
# Main execution
# -------------------------------------------------
def main():
    image_path = "test.jpg"  # Change image file here

    if not os.path.exists(image_path):
        print("❌ Image file not found!")
        return

    caption = generate_caption(image_path)
    print("\n🖼️ Image:", image_path)
    print("📝 Caption:", caption)

if __name__ == "__main__":
    main()