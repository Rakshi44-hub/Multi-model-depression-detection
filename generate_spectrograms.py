import os
import glob
from src.preprocess import process_raw_audio
from PIL import Image

def generate_dataset_spectrograms():
    raw_base = os.path.join("data", "raw")
    output_base = os.path.join("data", "spectrograms")
    categories = ["Normal", "Stage_1", "Stage_2"]

    for cat in categories:
        raw_dir = os.path.join(raw_base, cat)
        out_dir = os.path.join(output_base, cat)
        os.makedirs(out_dir, exist_ok=True)

        audio_files = glob.glob(os.path.join(raw_dir, "*.wav")) + glob.glob(os.path.join(raw_dir, "*.mp3"))
        print(f"Processing {len(audio_files)} files in {cat}...")

        for file_path in audio_files:
            file_name = os.path.basename(file_path).rsplit(".", 1)[0] + ".png"
            dest_path = os.path.join(out_dir, file_name)
            
            try:
                _, spec_img = process_raw_audio(file_path)
                Image.fromarray(spec_img).save(dest_path)
            except Exception as e:
                print(f"Failed processing {file_path}: {e}")

if __name__ == "__main__":
    generate_dataset_spectrograms()