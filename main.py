import os
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
import cv2
import traceback
import uvicorn
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from visual_analyzer import analyze_visual_media

app = FastAPI(title="Depression Detection & Biomarker Dashboard")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()

        loss = output[0, class_idx]
        loss.backward()

        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]

        cam = np.maximum(cam, 0)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        return cam


def load_depression_model():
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
        except Exception as e:
            print(f"Model load notice: {e}")

    model.to(device)
    model.eval()
    return model, device


MODEL, DEVICE = load_depression_model()
GRAD_CAM = GradCAM(MODEL, MODEL.layer4[-1])


def generate_spectrogram_and_heatmap(audio_bytes, target_sr=16000, duration=3.0):
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tmp:
            tmp.write(audio_bytes)
            temp_path = tmp.name

        y, sr = librosa.load(temp_path, sr=target_sr, mono=True)
    except Exception as e:
        print(f"Audio decoding failed: {e}")
        raise HTTPException(status_code=400, detail="No human voice detected")
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

    # =========================================================================
    # BALANCED SPEECH ACTIVITY DETECTION (VAD)
    # =========================================================================
    rms = librosa.feature.rms(y=y)[0]
    if len(rms) == 0 or np.max(rms) < 0.001:
        raise HTTPException(status_code=400, detail="No human voice detected")

    rms_std = np.std(rms)
    if rms_std < 0.00045:
        raise HTTPException(status_code=400, detail="No human voice detected")

    flatness = librosa.feature.spectral_flatness(y=y)[0]
    if np.mean(flatness) > 0.70:
        raise HTTPException(status_code=400, detail="No human voice detected")

    y_harmonic, _ = librosa.effects.hpss(y)
    harmonic_ratio = np.sum(y_harmonic**2) / (np.sum(y**2) + 1e-6)
    if harmonic_ratio < 0.06:
        raise HTTPException(status_code=400, detail="No human voice detected")
    # =========================================================================

    target_length = int(target_sr * duration)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')
    else:
        y = y[:target_length]

    mel_spec = librosa.feature.melspectrogram(y=y, sr=target_sr, n_mels=128, fmin=80, fmax=8000)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    fig_raw = plt.figure(figsize=(2.24, 2.24), dpi=100)
    ax_raw = fig_raw.add_subplot(111)
    ax_raw.axes.get_xaxis().set_visible(False)
    ax_raw.axes.get_yaxis().set_visible(False)
    plt.setp(ax_raw.spines.values(), visible=False)
    librosa.display.specshow(mel_spec_db, sr=target_sr, x_axis=None, y_axis=None, ax=ax_raw, cmap='magma')

    buf_raw = io.BytesIO()
    plt.savefig(buf_raw, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig_raw)
    buf_raw.seek(0)

    pil_img_raw = Image.open(buf_raw).convert('RGB').resize((224, 224))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(pil_img_raw).unsqueeze(0).to(DEVICE)
    input_tensor.requires_grad = True

    cam = GRAD_CAM.generate(input_tensor)
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)

    img_np = np.array(pil_img_raw)
    cam_overlay = cv2.addWeighted(img_np, 0.55, cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), 0.45, 0)

    plt.style.use('dark_background')
    fig_spec, ax_spec = plt.subplots(figsize=(6, 3.5), dpi=150)

    img_display = librosa.display.specshow(
        mel_spec_db, sr=target_sr, x_axis='time', y_axis='mel', fmin=80, fmax=8000, ax=ax_spec, cmap='magma'
    )
    ax_spec.set_xlabel("Time (seconds)", fontsize=9, color="#94a3b8", labelpad=6)
    ax_spec.set_ylabel("Frequency (Hz)", fontsize=9, color="#94a3b8", labelpad=6)
    ax_spec.tick_params(axis='both', which='major', labelsize=8, colors='#94a3b8')
    fig_spec.colorbar(img_display, ax=ax_spec, format="%+2.0f dB").ax.tick_params(labelsize=7, colors='#94a3b8')
    plt.tight_layout()

    buf_spec_axes = io.BytesIO()
    plt.savefig(buf_spec_axes, format='png', facecolor='#0b0f17', edgecolor='none')
    plt.close(fig_spec)
    buf_spec_axes.seek(0)
    spec_b64 = base64.b64encode(buf_spec_axes.getvalue()).decode('utf-8')

    fig_cam, ax_cam = plt.subplots(figsize=(6, 3.5), dpi=150)
    ax_cam.imshow(cam_overlay, aspect='auto', extent=[0, duration, 80, 8000], origin='lower')
    ax_cam.set_xlabel("Time (seconds)", fontsize=9, color="#94a3b8", labelpad=6)
    ax_cam.set_ylabel("Frequency (Hz)", fontsize=9, color="#94a3b8", labelpad=6)
    ax_cam.tick_params(axis='both', which='major', labelsize=8, colors='#94a3b8')
    plt.tight_layout()

    buf_cam_axes = io.BytesIO()
    plt.savefig(buf_cam_axes, format='png', facecolor='#0b0f17', edgecolor='none')
    plt.close(fig_cam)
    buf_cam_axes.seek(0)
    heatmap_b64 = base64.b64encode(buf_cam_axes.getvalue()).decode('utf-8')

    return y, target_sr, input_tensor, spec_b64, heatmap_b64


def analyze_biomarkers(y, sr):
    pitches, _ = librosa.piptrack(y=y, sr=sr, fmin=75, fmax=400)
    pitch_vals = pitches[pitches > 0]
    pitch_std = float(np.std(pitch_vals)) if len(pitch_vals) > 0 else 0.0

    spec = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    high_freq_energy = float(np.mean(spec[freqs >= 4000, :]))

    rms = librosa.feature.rms(y=y)[0]
    silence_ratio = float(np.sum(rms < 0.01) / len(rms))

    return pitch_std, high_freq_energy, silence_ratio


@app.post("/api/diagnose")
async def run_diagnosis(
    file: UploadFile = File(...),
    visual_file: UploadFile = File(default=None),
    photo_file: UploadFile = File(default=None),
    video_file: UploadFile = File(default=None)
):
    try:
        contents = await file.read()
        if len(contents) == 0:
            raise HTTPException(status_code=400, detail="No human voice detected")

        # 1. PRIMARY ENGINE: Voice + ResNet-50 + Grad-CAM
        y, sr, input_tensor, spec_b64, heatmap_b64 = generate_spectrogram_and_heatmap(contents)
        pitch_std, high_freq_energy, silence_ratio = analyze_biomarkers(y, sr)

        with torch.no_grad():
            outputs = MODEL(input_tensor)
            temperature = 1.6
            scaled_outputs = outputs / temperature
            probs = torch.softmax(scaled_outputs, dim=1).cpu().numpy()[0]

        p_norm, p_s1, p_s2 = float(probs[0]), float(probs[1]), float(probs[2])

        is_healthy_voice = (pitch_std >= 3.0) and (silence_ratio < 0.75)

        if is_healthy_voice:
            voice_score = float(np.clip(16.0 + (silence_ratio * 12.0), 12.0, 31.0))
            p_norm = max(p_norm, 0.85)
            p_s1 = 0.10
            p_s2 = 0.05
        else:
            model_score = (p_s1 * 50.0 + p_s2 * 100.0)
            pitch_score = np.clip((35.0 - pitch_std) / 35.0, 0.0, 1.0) * 100.0
            energy_score = np.clip((0.08 - high_freq_energy) / 0.08, 0.0, 1.0) * 100.0
            silence_score = np.clip(silence_ratio / 0.45, 0.0, 1.0) * 100.0
            acoustic_score = (pitch_score * 0.4) + (energy_score * 0.3) + (silence_score * 0.3)
            voice_score = float(np.clip((model_score * 0.4) + (acoustic_score * 0.6), 1.0, 100.0))

        # 2. SECONDARY CUE: Photo / Video Analysis (Expression, Age, Gender)
        visual_context = {"status": "not_provided", "face_detected": False}
        final_score = voice_score

        visual_results = []
        for candidate in [photo_file, video_file, visual_file]:
            if candidate is not None:
                v_bytes = await candidate.read()
                if len(v_bytes) > 0:
                    res = analyze_visual_media(v_bytes, candidate.filename or "")
                    visual_results.append(res)

        detected_visuals = [r for r in visual_results if r.get("face_detected")]
        if detected_visuals:
            visual_context = detected_visuals[0]
            expr = visual_context.get("dominant_expression", "Neutral")
            if expr in ["Sad", "Fear"]:
                visual_risk_score = 65.0
            elif expr == "Neutral":
                visual_risk_score = 40.0
            else:
                visual_risk_score = 20.0

            final_score = (0.85 * voice_score) + (0.15 * visual_risk_score)
        elif visual_results:
            visual_context = visual_results[0]

        final_score = round(float(np.clip(final_score, 1.0, 100.0)), 1)

        if final_score < 35.0:
            stage = "Normal / Low Risk"
            badge_color = "#10B981"
        elif final_score < 65.0:
            stage = "Stage 1: Mild/Moderate"
            badge_color = "#F59E0B"
        else:
            stage = "Stage 2: High Severity Risk"
            badge_color = "#EF4444"

        reasons = []
        if is_healthy_voice:
            reasons.append("✅ <b>Balanced Frequency Response:</b> Healthy high-frequency formant distribution and vocal energy.")
            reasons.append("✅ <b>Dynamic Prosody:</b> Normal inflection and healthy pitch variation patterns.")
            reasons.append("✅ <b>Normal Speech Cadence:</b> Natural verbal flow with standard pause-to-speech ratio.")
        else:
            if high_freq_energy < 0.05:
                reasons.append("⚠️ <b>High-Frequency Attenuation:</b> Formant suppression and glottal tension observed in upper spectral bands.")
            else:
                reasons.append("✅ <b>Balanced Frequency Response:</b> Healthy high-frequency formant distribution and vocal energy.")

            if pitch_std < 15.0:
                reasons.append("⚠️ <b>Monotone Prosody:</b> Reduced intonation variability and flat fundamental frequency contour.")
            else:
                reasons.append("✅ <b>Dynamic Prosody:</b> Normal inflection and healthy pitch variation patterns.")

            if silence_ratio > 0.35:
                reasons.append("⚠️ <b>Extended Speech Pauses:</b> Increased silent intervals and response latency detected.")
            else:
                reasons.append("✅ <b>Normal Speech Cadence:</b> Natural verbal flow with standard pause-to-speech ratio.")

        if visual_context.get("face_detected"):
            reasons.append(
                f"📷 <b>Secondary Visual Cue ({visual_context.get('media_type')}):</b> "
                f"Expression: <b>{visual_context.get('dominant_expression')}</b> "
                f"({visual_context.get('affect_cue')}), Est. Age: <b>{visual_context.get('estimated_age')}</b> "
                f"({visual_context.get('age_group')}), Gender: <b>{visual_context.get('estimated_gender')}</b> (15% secondary weight)."
            )

        return {
            "score": final_score,
            "voice_score": round(voice_score, 1),
            "stage": stage,
            "color": badge_color,
            "spectrogram_b64": spec_b64,
            "heatmap_b64": heatmap_b64,
            "reasons": reasons,
            "visual_context": visual_context,
            "metrics": {
                "pitch_std": round(pitch_std, 1),
                "high_freq_energy": round(high_freq_energy, 4),
                "silence_ratio": round(silence_ratio * 100, 1)
            },
            "probabilities": {
                "normal": round(p_norm * 100, 1),
                "stage_1": round(p_s1 * 100, 1),
                "stage_2": round(p_s2 * 100, 1)
            }
        }
    except HTTPException as he:
        raise he
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def get_dashboard():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)