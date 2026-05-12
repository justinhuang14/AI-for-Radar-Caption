import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

CKPT_DIR = "outputs/blip-radar-caption/final"

def main(image_path: str):
    processor = BlipProcessor.from_pretrained(CKPT_DIR)
    model = BlipForConditionalGeneration.from_pretrained(CKPT_DIR)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=5
        )
    caption = processor.decode(out[0], skip_special_tokens=True)
    print("Caption:", caption)

if __name__ == "__main__":
    # Replace with an actual generated image path
    main("data/images/val/val_000000.png")
