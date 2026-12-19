import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import io
from PIL import Image

def process_raw_audio(audio_path, target_sr=16000, duration=3.0):
    """Loads audio, clips/pads to fixed length, and returns RGB Mel-Spectrogram array."""
    # Load audio
    y, sr = librosa.load(audio_path, sr=target_sr)
    
    target_length = int(target_sr * duration)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')
    else:
        y = y[:target_length]
        
    # Generate Log-Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, 
        sr=sr, 
        n_mels=128, 
        fmax=8000
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Render to 224x224 RGB image
    fig = plt.figure(figsize=(2.24, 2.24), dpi=100)
    ax = fig.add_subplot(111)
    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)
    plt.setp(ax.spines.values(), visible=False)
    
    librosa.display.specshow(mel_spec_db, sr=sr, x_axis=None, y_axis=None, ax=ax, cmap='magma')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    
    img = Image.open(buf).convert('RGB').resize((224, 224))
    return y, np.array(img)