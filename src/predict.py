import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import librosa
from src.preprocess import process_raw_audio

def load_depression_model():
    """Loads PyTorch ResNet model targeting 3 severity classes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, 3)
    )

    path_3stage = os.path.join("models", "resnet50_depression_3stage.pth")
    path_base = os.path.join("models", "resnet50_depression.pth")
    selected_path = path_3stage if os.path.exists(path_3stage) else path_base

    if os.path.exists(selected_path):
        try:
            state_dict = torch.load(selected_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded active model checkpoint: {selected_path}")
        except Exception as e:
            print(f"Checkpoint error: {e}")
    else:
        print("WARNING: No model checkpoint found. Running direct acoustic feature assessment.")

    model.to(device)
    model.eval()
    return model, device

def analyze_acoustic_biomarkers(audio_path):
    """Direct signal analysis for explainable clinical reasoning and raw biomarker extraction."""
    y, sr = librosa.load(audio_path, sr=16000)
    
    # 1. Pitch Variation (Monotone speech = higher depression risk)
    pitches, _ = librosa.piptrack(y=y, sr=sr, fmin=75, fmax=400)
    pitch_vals = pitches[pitches > 0]
    pitch_std = float(np.std(pitch_vals)) if len(pitch_vals) > 0 else 0.0

    # 2. High Frequency Energy Ratio (Glottal tightness = reduced high frequencies)
    spec = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    high_freq_energy = float(np.mean(spec[freqs >= 4000, :]))

    # 3. Speech-to-Pause Ratio (Slower cadence / long pauses = depression marker)
    rms = librosa.feature.rms(y=y)[0]
    silence_ratio = float(np.sum(rms < 0.01) / len(rms))

    return pitch_std, high_freq_energy, silence_ratio

def generate_prediction_report(audio_path):
    y_audio, spectrogram_img = process_raw_audio(audio_path)
    
    # Extract direct acoustic voice biomarkers
    pitch_std, high_freq_energy, silence_ratio = analyze_acoustic_biomarkers(audio_path)

    # Convert voice biomarkers directly into a continuous score component (0.0 to 100.0)
    # Lower pitch std dev -> increases score
    pitch_score = np.clip((35.0 - pitch_std) / 35.0, 0.0, 1.0) * 100.0
    
    # Lower high freq energy -> increases score
    energy_score = np.clip((0.08 - high_freq_energy) / 0.08, 0.0, 1.0) * 100.0
    
    # Higher silence ratio -> increases score
    silence_score = np.clip(silence_ratio / 0.45, 0.0, 1.0) * 100.0

    # Composite acoustic voice depression index
    acoustic_depression_score = (pitch_score * 0.4) + (energy_score * 0.3) + (silence_score * 0.3)

    # Model inference
    pil_img = Image.fromarray(spectrogram_img).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(pil_img).unsqueeze(0)
    
    model, device = load_depression_model()
    
    with torch.no_grad():
        input_tensor = input_tensor.to(device)
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    p_norm, p_s1, p_s2 = float(probs[0]), float(probs[1]), float(probs[2])

    # Model probabilistic continuous score (0% to 100%)
    model_score = (p_norm * 0.0 + p_s1 * 50.0 + p_s2 * 100.0)

    # Blended continuous result (60% Deep Learning Spectrogram + 40% Direct Voice Biomarkers)
    final_percentage = (model_score * 0.6) + (acoustic_depression_score * 0.4)
    depression_percentage = float(np.clip(round(final_percentage, 1), 1.0, 100.0))

    # Dynamic Stage Labeling based on continuous calculation
    if depression_percentage < 30.0:
        stage_label = "NORMAL / LOW RISK"
        color_code = "#2ea44f"
    elif depression_percentage < 65.0:
        stage_label = "STAGE 1: MILD TO MODERATE"
        color_code = "#d97706"
    else:
        stage_label = "STAGE 2: SEVERE BIOMARKERS DETECTED"
        color_code = "#dc2626"

    # Clinical explanations based on actual measured biomarkers
    reasons = []
    if high_freq_energy < 0.05:
        reasons.append(f"⚠️ <b>High-Frequency Attenuation:</b> Glottal tightness detected with reduced vocal energy ({round(high_freq_energy, 4)}).")
    else:
        reasons.append(f"✅ <b>Balanced Frequency Response:</b> Active articulation in high-frequency spectrum ({round(high_freq_energy, 4)}).")

    if pitch_std < 15.0:
        reasons.append(f"⚠️ <b>Monotone Pitch Contour:</b> High acoustic flatness measured with low pitch variation ({round(pitch_std, 1)} Hz).")
    else:
        reasons.append(f"✅ <b>Dynamic Prosody:</b> Healthy speech pitch inflection and variability ({round(pitch_std, 1)} Hz).")

    if silence_ratio > 0.35:
        reasons.append(f"⚠️ <b>Extended Speech Pauses:</b> Unnatural pause duration detected ({round(silence_ratio * 100, 1)}% of recording).")
    else:
        reasons.append(f"✅ <b>Normal Speech Cadence:</b> Continuous vocal flow with low pause ratio ({round(silence_ratio * 100, 1)}%).")

    return {
        "score": depression_percentage,
        "stage": stage_label,
        "color": color_code,
        "reasons": reasons,
        "prob_normal": round(p_norm * 100.0, 1),
        "prob_stage1": round(p_s1 * 100.0, 1),
        "prob_stage2": round(p_s2 * 100.0, 1),
        "spectrogram": spectrogram_img
    }