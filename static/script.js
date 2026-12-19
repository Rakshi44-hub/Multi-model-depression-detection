lucide.createIcons();

const printDateEl = document.getElementById('print-date');
if (printDateEl) printDateEl.innerText = new Date().toLocaleString();

let isDarkMode = true;
let selectedFile = null;
let selectedPhotoFile = null;
let selectedVideoFile = null;

let mediaStream = null;
let audioContext = null;
let analyserNode = null;
let microphoneSource = null;
let scriptProcessor = null;
let audioBuffers = [];
let audioBufferLength = 0;

let videoRecorder = null;
let videoChunks = [];
let currentAudioUrl = null;
let currentVideoUrl = null;
let currentLivePhotoUrl = null;

let isRecording = false;
let isToggleLocked = false;
let micAnimFrame = null;
let recordStartTime = 0;
let recordTimerInterval = null;

const PHOTO_HELPER_DEFAULT = "Optional photo for expression, age & gender cues — adding photo & video provides a more accurate multimodal result.";
const VIDEO_HELPER_DEFAULT = "Optional video clip — combining photo & video with voice gives a more accurate assessment (or shoots automatically in Live Record).";
const VISUAL_NOTE_DEFAULT = "Optional visual context: adding a photo and/or video provides a more accurate multimodal result; voice-only runs at 100% weight.";

function toggleTheme() {
    isDarkMode = !isDarkMode;
    const body = document.getElementById('app-body');
    const sunIcon = document.getElementById('sun-icon');
    const moonIcon = document.getElementById('moon-icon');

    if (isDarkMode) {
        body.classList.remove('light');
        body.classList.add('bg-slate-950', 'text-slate-100');
        if (sunIcon) sunIcon.classList.remove('hidden');
        if (moonIcon) moonIcon.classList.add('hidden');
    } else {
        body.classList.add('light');
        body.classList.remove('bg-slate-950', 'text-slate-100');
        if (sunIcon) sunIcon.classList.add('hidden');
        if (moonIcon) moonIcon.classList.remove('hidden');
    }
}

const radarCanvas = document.getElementById('radarChart');
const radarChart = radarCanvas ? new Chart(radarCanvas.getContext('2d'), {
    type: 'radar',
    data: {
        labels: ['Pitch Variability', 'High Freq Attenuation', 'Silence Duration', 'Glottal Perturbation', 'Formant Dispersion'],
        datasets: [{
            label: 'Biomarker Severity',
            data: [0, 0, 0, 0, 0],
            backgroundColor: 'rgba(6, 182, 212, 0.25)',
            borderColor: '#06b6d4',
            borderWidth: 2,
            pointBackgroundColor: '#10b981'
        }]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
            r: {
                angleLines: { color: 'rgba(255, 255, 255, 0.1)' },
                grid: { color: 'rgba(255, 255, 255, 0.1)' },
                pointLabels: { color: '#94a3b8', font: { size: 9 } },
                ticks: { display: false },
                suggestedMin: 0,
                suggestedMax: 100
            }
        }
    }
}) : null;

const probCanvas = document.getElementById('probChart');
const probChart = probCanvas ? new Chart(probCanvas.getContext('2d'), {
    type: 'bar',
    data: {
        labels: ['Normal', 'Stage 1 (Mild)', 'Stage 2 (Severe)'],
        datasets: [{
            label: 'Probability (%)',
            data: [0, 0, 0],
            backgroundColor: ['#10B981', '#F59E0B', '#EF4444'],
            borderRadius: 6
        }]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
            y: { beginAtZero: true, max: 100, grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: '#64748b' } },
            x: { grid: { display: false }, ticks: { color: '#94a3b8', font: { size: 10 } } }
        }
    }
}) : null;

function switchInputTab(tab) {
    const uploadTab = document.getElementById('input-tab-upload');
    const micTab = document.getElementById('input-tab-mic');
    const uploadBtn = document.getElementById('tab-upload-btn');
    const micBtn = document.getElementById('tab-mic-btn');
    const visualUploadSection = document.getElementById('visual-upload-section');

    if (tab === 'upload') {
        if (uploadTab) uploadTab.classList.remove('hidden');
        if (micTab) micTab.classList.add('hidden');
        if (visualUploadSection) visualUploadSection.classList.remove('hidden');
        if (uploadBtn) uploadBtn.className = "px-2.5 py-1 text-xs font-medium rounded-md bg-cyan-600 text-white shadow-sm transition whitespace-nowrap";
        if (micBtn) micBtn.className = "px-2.5 py-1 text-xs font-medium rounded-md text-slate-400 hover:text-white transition whitespace-nowrap";
    } else {
        if (uploadTab) uploadTab.classList.add('hidden');
        if (micTab) micTab.classList.remove('hidden');
        if (visualUploadSection) visualUploadSection.classList.add('hidden');
        if (micBtn) micBtn.className = "px-2.5 py-1 text-xs font-medium rounded-md bg-cyan-600 text-white shadow-sm transition whitespace-nowrap";
        if (uploadBtn) uploadBtn.className = "px-2.5 py-1 text-xs font-medium rounded-md text-slate-400 hover:text-white transition whitespace-nowrap";
    }
}

function hasLiveVideoAndAudio(stream) {
    if (!stream || !stream.active) return false;
    const videoTracks = stream.getVideoTracks().filter(t => t.readyState === 'live');
    const audioTracks = stream.getAudioTracks().filter(t => t.readyState === 'live');
    return videoTracks.length > 0 && audioTracks.length > 0;
}

async function requestMediaStreamFast() {
    if (hasLiveVideoAndAudio(mediaStream)) return mediaStream;

    if (mediaStream) {
        mediaStream.getTracks().forEach(track => {
            try { track.stop(); } catch (e) {}
        });
        mediaStream = null;
    }

    const constraints = {
        audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true
        },
        video: {
            width: { ideal: 480, max: 640 },
            height: { ideal: 360, max: 480 },
            frameRate: { ideal: 20, max: 24 },
            facingMode: "user"
        }
    };

    mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
    return mediaStream;
}

async function ensureCameraPreview() {
    const videoEl = document.getElementById('live-cam-preview');
    const camPlaceholder = document.getElementById('cam-placeholder');
    const statusLabel = document.getElementById('mic-status-label');

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
        if (statusLabel) {
            statusLabel.innerHTML = `<span class="text-rose-400">Camera API unavailable (use HTTPS or localhost)</span>`;
        }
        return false;
    }

    try {
        const stream = await requestMediaStreamFast();
        if (videoEl) {
            if (videoEl.srcObject !== stream) {
                videoEl.srcObject = stream;
            }
            videoEl.classList.remove('hidden');
            if (videoEl.paused) {
                await videoEl.play().catch(() => {});
            }
            if (videoEl.readyState < 2) {
                await new Promise((resolve) => {
                    const onReady = () => {
                        videoEl.removeEventListener('loadeddata', onReady);
                        resolve();
                    };
                    videoEl.addEventListener('loadeddata', onReady);
                    setTimeout(resolve, 700);
                });
            }
        }
        if (camPlaceholder) {
            camPlaceholder.classList.add('hidden');
        }
        return true;
    } catch (err) {
        console.error("Camera preview error:", err && err.name, err && err.message);
        if (statusLabel) {
            statusLabel.innerHTML = `<span class="text-rose-400">Camera / Mic Error (${err && err.name ? err.name : 'Error'})</span>`;
        }
        return false;
    }
}

async function captureLivePhoto() {
    const videoEl = document.getElementById('live-cam-preview');
    const canvasEl = document.getElementById('live-photo-canvas');
    const statusLabel = document.getElementById('mic-status-label');
    const playbackContainer = document.getElementById('audio-playback-container');
    const photoPreviewWrapper = document.getElementById('live-photo-preview-wrapper');
    const photoPreviewImg = document.getElementById('live-photo-preview');

    const ready = await ensureCameraPreview();
    if (!ready || !videoEl || !canvasEl) return;

    const w = videoEl.videoWidth || 480;
    const h = videoEl.videoHeight || 360;
    canvasEl.width = w;
    canvasEl.height = h;
    const ctx = canvasEl.getContext('2d');
    ctx.drawImage(videoEl, 0, 0, w, h);

    canvasEl.toBlob((blob) => {
        if (!blob) return;
        selectedPhotoFile = new File([blob], "live_photo_capture.jpg", { type: "image/jpeg" });

        if (currentLivePhotoUrl) {
            URL.revokeObjectURL(currentLivePhotoUrl);
        }
        currentLivePhotoUrl = URL.createObjectURL(blob);

        if (photoPreviewImg && photoPreviewWrapper && playbackContainer) {
            photoPreviewImg.src = currentLivePhotoUrl;
            photoPreviewWrapper.classList.remove('hidden');
            playbackContainer.classList.remove('hidden');
        }

        const photoLabelEl = document.getElementById('photo-file-label');
        if (photoLabelEl) {
            photoLabelEl.innerText = `Live photo ready: live_photo_capture.jpg (${(blob.size / 1024).toFixed(1)} KB) — enhances multimodal accuracy.`;
        }

        const analyzeBtn = document.getElementById('analyze-btn');
        if (analyzeBtn && selectedFile) {
            analyzeBtn.disabled = false;
        }

        if (statusLabel && !isRecording) {
            statusLabel.innerHTML = `<span class="text-amber-300">Live photo captured (live_photo_capture.jpg)</span>`;
        }
    }, "image/jpeg", 0.85);
}

function cleanupRecordingResources() {
    if (recordTimerInterval) {
        clearInterval(recordTimerInterval);
        recordTimerInterval = null;
    }
    if (micAnimFrame) {
        cancelAnimationFrame(micAnimFrame);
        micAnimFrame = null;
    }
    if (videoRecorder && videoRecorder.state !== 'inactive') {
        try { videoRecorder.stop(); } catch (e) {}
    }
    videoRecorder = null;

    if (scriptProcessor) {
        try { scriptProcessor.disconnect(); } catch (e) {}
        scriptProcessor = null;
    }
    if (microphoneSource) {
        try { microphoneSource.disconnect(); } catch (e) {}
        microphoneSource = null;
    }
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => {
            try { track.stop(); } catch (e) {}
        });
        mediaStream = null;
    }
    if (audioContext && audioContext.state !== 'closed') {
        try { audioContext.close(); } catch (e) {}
        audioContext = null;
    }

    const previewEl = document.getElementById('live-cam-preview');
    const camPlaceholder = document.getElementById('cam-placeholder');
    if (previewEl) {
        previewEl.srcObject = null;
        previewEl.classList.add('hidden');
    }
    if (camPlaceholder) {
        camPlaceholder.classList.remove('hidden');
    }
}

function resetVisualContextUI(noteText = VISUAL_NOTE_DEFAULT) {
    const badge = document.getElementById('visual-status-badge');
    if (badge) {
        badge.innerText = "Voice-Only Mode (100%)";
        badge.className = "px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-slate-800 text-slate-400 border border-slate-700";
    }
    const exprEl = document.getElementById('vis-expression');
    const affectEl = document.getElementById('vis-affect');
    const ageEl = document.getElementById('vis-age');
    const genderEl = document.getElementById('vis-gender');
    const noteEl = document.getElementById('vis-context-note');

    if (exprEl) exprEl.innerText = "--";
    if (affectEl) affectEl.innerText = "--";
    if (ageEl) ageEl.innerText = "--";
    if (genderEl) genderEl.innerText = "--";
    if (noteEl) noteEl.innerText = noteText;
}

function resetInputState() {
    cleanupRecordingResources();

    if (currentAudioUrl) {
        URL.revokeObjectURL(currentAudioUrl);
        currentAudioUrl = null;
    }
    if (currentVideoUrl) {
        URL.revokeObjectURL(currentVideoUrl);
        currentVideoUrl = null;
    }
    if (currentLivePhotoUrl) {
        URL.revokeObjectURL(currentLivePhotoUrl);
        currentLivePhotoUrl = null;
    }

    selectedFile = null;
    selectedPhotoFile = null;
    selectedVideoFile = null;
    audioBuffers = [];
    audioBufferLength = 0;
    videoChunks = [];
    isRecording = false;
    isToggleLocked = false;

    const audioInputEl = document.getElementById('audio-input');
    if (audioInputEl) audioInputEl.value = "";

    const photoInputEl = document.getElementById('photo-input');
    if (photoInputEl) photoInputEl.value = "";

    const videoInputEl = document.getElementById('video-input');
    if (videoInputEl) videoInputEl.value = "";

    const photoLabelEl = document.getElementById('photo-file-label');
    if (photoLabelEl) photoLabelEl.innerText = PHOTO_HELPER_DEFAULT;

    const videoLabelEl = document.getElementById('video-file-label');
    if (videoLabelEl) videoLabelEl.innerText = VIDEO_HELPER_DEFAULT;

    const recordBtn = document.getElementById('record-btn');
    const recordBtnText = document.getElementById('record-btn-text');
    if (recordBtn) {
        recordBtn.classList.remove('bg-rose-600', 'animate-pulse');
        recordBtn.classList.add('bg-cyan-600');
        if (recordBtnText) recordBtnText.innerText = "Start Recording";
    }

    const statusLabel = document.getElementById('mic-status-label');
    if (statusLabel) statusLabel.innerHTML = `<span>Ready to record voice &amp; video</span>`;

    const indicatorDot = document.getElementById('mic-indicator-dot');
    if (indicatorDot) indicatorDot.className = "w-2 h-2 rounded-full bg-slate-500";

    const timerEl = document.getElementById('mic-timer');
    if (timerEl) timerEl.innerText = "00:00 / 00:30";

    const fileLabel = document.getElementById('file-label');
    if (fileLabel) fileLabel.innerText = "Drop acoustic file or browse";

    const waveformPlaceholder = document.getElementById('waveform-placeholder');
    if (waveformPlaceholder) waveformPlaceholder.classList.remove('hidden');

    const playbackContainer = document.getElementById('audio-playback-container');
    if (playbackContainer) playbackContainer.classList.add('hidden');

    const photoPreviewWrapper = document.getElementById('live-photo-preview-wrapper');
    if (photoPreviewWrapper) photoPreviewWrapper.classList.add('hidden');

    const photoPreviewImg = document.getElementById('live-photo-preview');
    if (photoPreviewImg) photoPreviewImg.src = "";

    const videoPlaybackWrapper = document.getElementById('video-playback-wrapper');
    if (videoPlaybackWrapper) videoPlaybackWrapper.classList.add('hidden');

    const audioElement = document.getElementById('mic-audio-playback');
    if (audioElement) {
        audioElement.pause();
        audioElement.src = "";
    }

    const videoElement = document.getElementById('recorded-video-playback');
    if (videoElement) {
        videoElement.pause();
        videoElement.src = "";
    }

    const canvas = document.getElementById('mic-waveform');
    if (canvas) {
        const canvasCtx = canvas.getContext('2d');
        canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
    }

    const analyzeBtn = document.getElementById('analyze-btn');
    if (analyzeBtn) analyzeBtn.disabled = true;
}

function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    function writeString(view, offset, string) {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    }

    writeString(view, 0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(view, 8, 'WAVE');
    writeString(view, 12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(view, 36, 'data');
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
        let s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }

    return new Blob([view], { type: 'audio/wav' });
}

function stopLiveVideoPromise() {
    return new Promise((resolve) => {
        if (!videoRecorder || videoRecorder.state === 'inactive') {
            resolve();
            return;
        }
        const prevOnStop = videoRecorder.onstop;
        videoRecorder.onstop = () => {
            if (typeof prevOnStop === 'function') prevOnStop();
            resolve();
        };
        try {
            videoRecorder.stop();
        } catch (e) {
            resolve();
        }
    });
}

function startVideoRecorderSafe(stream, videoPlaybackElement) {
    videoRecorder = null;
    videoChunks = [];

    if (typeof MediaRecorder === 'undefined' || !stream) return;

    const candidateMimeTypes = [
        'video/webm;codecs=vp8,opus',
        'video/webm',
        ''
    ];

    for (const mime of candidateMimeTypes) {
        try {
            if (mime && (!MediaRecorder.isTypeSupported || !MediaRecorder.isTypeSupported(mime))) {
                continue;
            }
            const opts = mime
                ? { mimeType: mime, videoBitsPerSecond: 600000 }
                : { videoBitsPerSecond: 600000 };
            try {
                videoRecorder = new MediaRecorder(stream, opts);
            } catch (e) {
                videoRecorder = mime
                    ? new MediaRecorder(stream, { mimeType: mime })
                    : new MediaRecorder(stream);
            }

            videoRecorder.ondataavailable = (ev) => {
                if (ev.data && ev.data.size > 0) {
                    videoChunks.push(ev.data);
                }
            };

            videoRecorder.onstop = () => {
                if (videoChunks.length > 0) {
                    const blobType = videoRecorder.mimeType || 'video/webm';
                    const vidBlob = new Blob(videoChunks, { type: blobType });
                    selectedVideoFile = new File([vidBlob], "live_recorded_video.webm", { type: blobType });

                    if (currentVideoUrl) URL.revokeObjectURL(currentVideoUrl);
                    currentVideoUrl = URL.createObjectURL(vidBlob);
                    if (videoPlaybackElement) {
                        videoPlaybackElement.src = currentVideoUrl;
                    }
                    const videoPlaybackWrapper = document.getElementById('video-playback-wrapper');
                    if (videoPlaybackWrapper) {
                        videoPlaybackWrapper.classList.remove('hidden');
                    }

                    const vidLabel = document.getElementById('video-file-label');
                    if (vidLabel) {
                        vidLabel.innerText = `Live shot ready: live_recorded_video.webm (${(vidBlob.size / 1024).toFixed(1)} KB) — combined with voice for stronger accuracy.`;
                    }
                }
            };

            videoRecorder.start(500);
            return;
        } catch (e) {
            console.warn("MediaRecorder attempt failed for mime:", mime, e);
            videoRecorder = null;
        }
    }
}

async function toggleRecording() {
    if (isToggleLocked) return;
    isToggleLocked = true;

    const recordBtn = document.getElementById('record-btn');
    const recordBtnText = document.getElementById('record-btn-text');
    const statusLabel = document.getElementById('mic-status-label');
    const indicatorDot = document.getElementById('mic-indicator-dot');
    const timerEl = document.getElementById('mic-timer');
    const playbackContainer = document.getElementById('audio-playback-container');
    const audioElement = document.getElementById('mic-audio-playback');
    const videoPlaybackWrapper = document.getElementById('video-playback-wrapper');
    const videoPlaybackElement = document.getElementById('recorded-video-playback');
    const previewEl = document.getElementById('live-cam-preview');
    const camPlaceholder = document.getElementById('cam-placeholder');

    if (!isRecording) {
        try {
            if (currentAudioUrl) {
                URL.revokeObjectURL(currentAudioUrl);
                currentAudioUrl = null;
            }
            if (currentVideoUrl) {
                URL.revokeObjectURL(currentVideoUrl);
                currentVideoUrl = null;
            }
            if (audioElement) audioElement.src = "";
            if (videoPlaybackElement) videoPlaybackElement.src = "";
            if (videoPlaybackWrapper) videoPlaybackWrapper.classList.add('hidden');
            if (!currentLivePhotoUrl && playbackContainer) {
                playbackContainer.classList.add('hidden');
            }

            selectedFile = null;
            selectedVideoFile = null;
            audioBuffers = [];
            audioBufferLength = 0;
            videoChunks = [];

            if (statusLabel) {
                statusLabel.innerHTML = `<span>Starting Mic &amp; Live Camera...</span>`;
            }
            if (indicatorDot) {
                indicatorDot.className = "w-2 h-2 rounded-full bg-amber-400 animate-pulse";
            }

            if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
                throw new Error("getUserMedia is not available in this browser context.");
            }

            const stream = await requestMediaStreamFast();
            if (!stream || stream.getAudioTracks().length === 0) {
                throw new Error("No active microphone audio track was returned.");
            }

            if (previewEl) {
                if (previewEl.srcObject !== stream) {
                    previewEl.srcObject = stream;
                }
                previewEl.classList.remove('hidden');
                if (previewEl.paused) {
                    await previewEl.play().catch(() => {});
                }
            }
            if (camPlaceholder) {
                camPlaceholder.classList.add('hidden');
            }

            startVideoRecorderSafe(stream, videoPlaybackElement);

            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) {
                throw new Error("AudioContext is not supported in this browser.");
            }

            audioContext = new AudioCtx();
            if (audioContext.state === 'suspended') {
                await audioContext.resume();
            }

            microphoneSource = audioContext.createMediaStreamSource(stream);
            analyserNode = audioContext.createAnalyser();
            analyserNode.fftSize = 1024;
            microphoneSource.connect(analyserNode);

            scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
            scriptProcessor.onaudioprocess = (e) => {
                if (!isRecording || !e || !e.inputBuffer) return;
                const channelData = e.inputBuffer.getChannelData(0);
                audioBuffers.push(new Float32Array(channelData));
                audioBufferLength += channelData.length;
            };

            microphoneSource.connect(scriptProcessor);
            scriptProcessor.connect(audioContext.destination);

            visualizeMicWaveform();
            isRecording = true;

            if (recordBtn) {
                recordBtn.classList.remove('bg-cyan-600');
                recordBtn.classList.add('bg-rose-600', 'animate-pulse');
            }
            if (recordBtnText) {
                recordBtnText.innerText = "Stop Session";
            }
            if (statusLabel) {
                statusLabel.innerHTML = `<span>Shooting Live Voice &amp; Video...</span>`;
            }
            if (indicatorDot) {
                indicatorDot.className = "w-2 h-2 rounded-full bg-rose-500 animate-ping";
            }

            recordStartTime = Date.now();
            if (timerEl) timerEl.innerText = "00:00 / 00:30";
            recordTimerInterval = setInterval(() => {
                if (!isRecording) {
                    clearInterval(recordTimerInterval);
                    return;
                }
                const elapsed = Math.floor((Date.now() - recordStartTime) / 1000);
                const secStr = String(elapsed).padStart(2, '0');
                if (timerEl) timerEl.innerText = `00:${secStr} / 00:30`;
                if (elapsed >= 30 && isRecording) {
                    toggleRecording();
                }
            }, 1000);

        } catch (err) {
            console.error("Live recording error:", err && err.name, err && err.message, err && err.stack);
            isRecording = false;
            cleanupRecordingResources();

            if (statusLabel) {
                statusLabel.innerHTML = `<span class="text-rose-400">Start Failed (${err && err.name ? err.name : 'Error'}): ${err && err.message ? err.message : 'Check permissions'}</span>`;
            }
            if (indicatorDot) {
                indicatorDot.className = "w-2 h-2 rounded-full bg-rose-500";
            }
            if (recordBtn) {
                recordBtn.classList.remove('bg-rose-600', 'animate-pulse');
                recordBtn.classList.add('bg-cyan-600');
            }
            if (recordBtnText) {
                recordBtnText.innerText = "Start Recording";
            }
        } finally {
            isToggleLocked = false;
        }
    } else {
        isRecording = false;

        if (recordTimerInterval) {
            clearInterval(recordTimerInterval);
            recordTimerInterval = null;
        }
        if (micAnimFrame) {
            cancelAnimationFrame(micAnimFrame);
            micAnimFrame = null;
        }

        await stopLiveVideoPromise();

        const mergedSamples = new Float32Array(audioBufferLength);
        let offset = 0;
        for (let i = 0; i < audioBuffers.length; i++) {
            mergedSamples.set(audioBuffers[i], offset);
            offset += audioBuffers[i].length;
        }

        const sampleRate = audioContext && audioContext.sampleRate ? audioContext.sampleRate : 16000;
        const wavBlob = encodeWAV(mergedSamples, sampleRate);
        selectedFile = new File([wavBlob], "recorded_session.wav", { type: "audio/wav" });

        if (currentAudioUrl) {
            URL.revokeObjectURL(currentAudioUrl);
        }
        currentAudioUrl = URL.createObjectURL(wavBlob);
        if (audioElement) audioElement.src = currentAudioUrl;
        if (playbackContainer) playbackContainer.classList.remove('hidden');

        const fileLabel = document.getElementById('file-label');
        if (fileLabel) fileLabel.innerText = "recorded_session.wav (Ready)";
        const analyzeBtn = document.getElementById('analyze-btn');
        if (analyzeBtn) analyzeBtn.disabled = false;

        if (statusLabel) {
            statusLabel.innerHTML = `<span class="text-emerald-400">Voice &amp; Video Captured</span>`;
        }
        if (indicatorDot) {
            indicatorDot.className = "w-2 h-2 rounded-full bg-emerald-400";
        }

        cleanupRecordingResources();

        if (recordBtn) {
            recordBtn.classList.remove('bg-rose-600', 'animate-pulse');
            recordBtn.classList.add('bg-cyan-600');
        }
        if (recordBtnText) {
            recordBtnText.innerText = "Start Recording";
        }
        isToggleLocked = false;
    }
}

function visualizeMicWaveform() {
    const canvas = document.getElementById('mic-waveform');
    const placeholder = document.getElementById('waveform-placeholder');
    if (placeholder) placeholder.classList.add('hidden');
    if (!canvas || !analyserNode) return;
    const canvasCtx = canvas.getContext('2d');

    canvas.width = canvas.clientWidth;
    canvas.height = canvas.clientHeight;

    const bufferLength = analyserNode.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    function draw() {
        if (!isRecording) return;
        micAnimFrame = requestAnimationFrame(draw);
        analyserNode.getByteTimeDomainData(dataArray);
        canvasCtx.fillStyle = '#0f172a';
        canvasCtx.fillRect(0, 0, canvas.width, canvas.height);
        canvasCtx.lineWidth = 2;
        canvasCtx.strokeStyle = '#06b6d4';
        canvasCtx.beginPath();
        const sliceWidth = canvas.width * 1.0 / bufferLength;
        let x = 0;
        for (let i = 0; i < bufferLength; i++) {
            const v = dataArray[i] / 128.0;
            const y = v * canvas.height / 2;
            if (i === 0) canvasCtx.moveTo(x, y);
            else canvasCtx.lineTo(x, y);
            x += sliceWidth;
        }
        canvasCtx.lineTo(canvas.width, canvas.height / 2);
        canvasCtx.stroke();
    }
    draw();
}

const dropZone = document.getElementById('drop-zone');
const audioInput = document.getElementById('audio-input');
const photoInput = document.getElementById('photo-input');
const videoInput = document.getElementById('video-input');

if (dropZone && audioInput) {
    dropZone.addEventListener('click', () => audioInput.click());
    audioInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            selectedFile = e.target.files[0];
            document.getElementById('file-label').innerText = selectedFile.name;
            document.getElementById('analyze-btn').disabled = false;
        }
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('border-cyan-500');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('border-cyan-500');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('border-cyan-500');
        if (e.dataTransfer.files.length > 0) {
            selectedFile = e.dataTransfer.files[0];
            document.getElementById('file-label').innerText = selectedFile.name;
            document.getElementById('analyze-btn').disabled = false;
        }
    });
}

if (photoInput) {
    photoInput.addEventListener('change', (e) => {
        const label = document.getElementById('photo-file-label');
        if (e.target.files.length > 0) {
            selectedPhotoFile = e.target.files[0];
            if (label) {
                label.innerText = `Photo attached: ${selectedPhotoFile.name} (${(selectedPhotoFile.size / 1024).toFixed(1)} KB) — adds visual cues for a more accurate result.`;
            }
        } else {
            selectedPhotoFile = null;
            if (label) {
                label.innerText = PHOTO_HELPER_DEFAULT;
            }
        }
    });
}

if (videoInput) {
    videoInput.addEventListener('change', (e) => {
        const label = document.getElementById('video-file-label');
        if (e.target.files.length > 0) {
            selectedVideoFile = e.target.files[0];
            if (label) {
                label.innerText = `Video attached: ${selectedVideoFile.name} (${(selectedVideoFile.size / 1024).toFixed(1)} KB) — adds temporal visual cues for a more accurate result.`;
            }
        } else {
            selectedVideoFile = null;
            if (label) {
                label.innerText = VIDEO_HELPER_DEFAULT;
            }
        }
    });
}

async function executeBackendAnalysis() {
    if (!selectedFile) return;

    if (isRecording) {
        cleanupRecordingResources();
    }

    const analyzeBtn = document.getElementById('analyze-btn');
    const analyzeText = document.getElementById('analyze-btn-text');
    const staticIcon = document.getElementById('analyze-static-icon');
    const spinner = document.getElementById('analyze-spinner');

    analyzeBtn.disabled = true;
    analyzeText.innerText = "Running Biomarker Scan...";

    staticIcon.classList.add('hidden');
    spinner.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', selectedFile);

    const photoElFile = selectedPhotoFile || (photoInput && photoInput.files && photoInput.files[0]);
    const videoElFile = selectedVideoFile || (videoInput && videoInput.files && videoInput.files[0]);

    if (photoElFile) {
        formData.append('photo_file', photoElFile, photoElFile.name);
    }
    if (videoElFile) {
        formData.append('video_file', videoElFile, videoElFile.name);
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 90000);

    try {
        const response = await fetch('/api/diagnose', {
            method: 'POST',
            body: formData,
            signal: controller.signal
        });

        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.detail || `Server returned HTTP ${response.status}`);
        }

        const result = await response.json();
        const payload = result.data || result;
        updateDashboardUI(payload, Boolean(photoElFile || videoElFile));

        resetInputState();

    } catch (error) {
        console.warn("Backend REST endpoint error:", error);
        const msg = error && error.name === 'AbortError'
            ? "Scan timed out after 90s — check backend frame sampling / model load time."
            : error.message;
        showErrorMessage(msg);
        analyzeBtn.disabled = false;
    } finally {
        clearTimeout(timeoutId);
        analyzeText.innerText = "Execute Biomarker Intelligence Scan";
        spinner.classList.add('hidden');
        staticIcon.classList.remove('hidden');
    }
}

function updateDashboardUI(data, hadVisualInput = false) {
    const score = data.score !== undefined ? data.score : 0;
    const voiceScore = data.voice_score !== undefined ? data.voice_score : score;
    const color = data.color || "#06b6d4";
    const stage = data.stage || "Evaluated";

    document.getElementById('risk-score').innerText = score + "%";
    document.getElementById('risk-score').style.color = color;

    const ring = document.getElementById('score-ring');
    ring.style.strokeDasharray = `${score}, 100`;
    ring.style.color = color;

    const badge = document.getElementById('stage-badge');
    badge.innerText = stage;
    badge.style.backgroundColor = color + "20";
    badge.style.color = color;
    badge.style.borderColor = color + "40";

    const vc = data.visual_context || {};
    const weightLabel = document.getElementById('weight-breakdown-label');
    if (weightLabel) {
        weightLabel.innerText = vc.face_detected
            ? `Voice Score: ${voiceScore}% (85%) + Visual Cue (15%)`
            : `Primary Voice Score: ${voiceScore}% (100% Voice-Only)`;
    }

    const visBadge = document.getElementById('visual-status-badge');
    const visNote = document.getElementById('vis-context-note');

    if (vc.face_detected) {
        if (visBadge) {
            visBadge.innerText = `${vc.media_type || 'Media'} Analyzed (15% Cue)`;
            visBadge.className = "px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-amber-500/20 text-amber-300 border border-amber-500/30";
        }
        document.getElementById('vis-expression').innerText = `${vc.dominant_expression} (${vc.expression_confidence}%)`;
        document.getElementById('vis-affect').innerText = vc.affect_cue || "--";
        document.getElementById('vis-age').innerText = `${vc.estimated_age} yrs (${vc.age_group})`;
        document.getElementById('vis-gender').innerText = vc.estimated_gender || "--";
        if (visNote) {
            visNote.innerText = `Face detected across ${vc.frames_analyzed || 1} frame sample(s); secondary visual cue applied at 15% weight for a more accurate multimodal evaluation.`;
        }
    } else {
        resetVisualContextUI(
            vc.note || (hadVisualInput
                ? "No clear face detected; running 100% primary vocal assessment. Adding a clear photo or video provides a more accurate multimodal result."
                : VISUAL_NOTE_DEFAULT)
        );
    }

    if (data.metrics) {
        document.getElementById('pitch-std-val').innerText = data.metrics.pitch_std !== undefined ? data.metrics.pitch_std : "--";
        document.getElementById('freq-energy-val').innerText = data.metrics.high_freq_energy !== undefined ? data.metrics.high_freq_energy : "--";
        document.getElementById('silence-ratio-val').innerText = data.metrics.silence_ratio !== undefined ? data.metrics.silence_ratio + "%" : "--";
    }

    if (radarChart) {
        const radarVals = [
            Math.min(100, Math.round(score * 0.9)),
            Math.min(100, Math.round(score * 1.1)),
            Math.min(100, Math.round(score * 0.85)),
            Math.min(100, Math.round(score * 0.95)),
            Math.min(100, Math.round(100 - score * 0.5))
        ];
        radarChart.data.datasets[0].data = radarVals;
        radarChart.data.datasets[0].borderColor = color;
        radarChart.update();
    }

    if (probChart && data.probabilities) {
        const normProb = data.probabilities.normal || 0;
        const st1Prob = data.probabilities.stage_1 || 0;
        const st2Prob = data.probabilities.stage_2 || 0;
        probChart.data.datasets[0].data = [normProb, st1Prob, st2Prob];
        probChart.update();
    }

    if (data.spectrogram_b64) {
        const specImg = document.getElementById('spec-img');
        specImg.src = data.spectrogram_b64.startsWith('data:') ? data.spectrogram_b64 : 'data:image/png;base64,' + data.spectrogram_b64;
        document.getElementById('spec-placeholder').classList.add('hidden');
        document.getElementById('spec-img-wrapper').classList.remove('hidden');
    }

    if (data.heatmap_b64) {
        const heatmapImg = document.getElementById('heatmap-img');
        heatmapImg.src = data.heatmap_b64.startsWith('data:') ? data.heatmap_b64 : 'data:image/png;base64,' + data.heatmap_b64;
        document.getElementById('heatmap-placeholder').classList.add('hidden');
        document.getElementById('heatmap-img-wrapper').classList.remove('hidden');
    }

    document.getElementById('spec-time-end').innerText = "Signal Evaluated";

    const container = document.getElementById('explanation-container');
    container.innerHTML = "";
    if (data.reasons && Array.isArray(data.reasons)) {
        data.reasons.forEach(reason => {
            const item = document.createElement('div');
            item.className = "bg-slate-950 p-3.5 rounded-xl border border-slate-800 text-slate-300 flex items-start space-x-2.5 shadow-sm";
            item.innerHTML = `
                <span class="p-1 bg-cyan-500/10 text-cyan-400 rounded mt-0.5"><i data-lucide="check-circle2" class="w-3.5 h-3.5"></i></span>
                <span class="leading-relaxed">${reason}</span>
            `;
            container.appendChild(item);
        });
    } else {
        container.innerHTML = `<div class="p-3 text-slate-400">No specific XAI reasons provided for this scan.</div>`;
    }
    lucide.createIcons();
}

function openModal(imgElementId) {
    const src = document.getElementById(imgElementId).src;
    if (!src) return;
    document.getElementById('modal-image').src = src;
    document.getElementById('zoom-modal').classList.remove('hidden');
}

function closeModal() {
    document.getElementById('zoom-modal').classList.add('hidden');
}

function showErrorMessage(msg) {
    const container = document.getElementById('explanation-container');
    const alertDiv = document.createElement('div');
    alertDiv.className = "col-span-2 p-3 bg-rose-500/10 border border-rose-500/30 text-rose-400 rounded-xl text-xs flex items-center gap-2 mb-2";
    alertDiv.innerHTML = `<i data-lucide="alert-triangle" class="w-4 h-4 shrink-0"></i> <span>${msg}</span>`;
    container.prepend(alertDiv);
    lucide.createIcons();
}

function resetDashboard() {
    resetInputState();
    resetVisualContextUI();

    document.getElementById('risk-score').innerText = "--%";
    document.getElementById('risk-score').style.color = "#64748b";
    document.getElementById('score-ring').style.strokeDasharray = "0, 100";

    const weightLabel = document.getElementById('weight-breakdown-label');
    if (weightLabel) weightLabel.innerText = "Voice Primary (85%) • Visual Secondary (15%)";

    const badge = document.getElementById('stage-badge');
    badge.innerText = "Awaiting Signal";
    badge.style.backgroundColor = "#1e293b";
    badge.style.color = "#94a3b8";

    document.getElementById('pitch-std-val').innerText = "--";
    document.getElementById('freq-energy-val').innerText = "--";
    document.getElementById('silence-ratio-val').innerText = "--";

    document.getElementById('spec-placeholder').classList.remove('hidden');
    document.getElementById('spec-img-wrapper').classList.add('hidden');
    document.getElementById('heatmap-placeholder').classList.remove('hidden');
    document.getElementById('heatmap-img-wrapper').classList.add('hidden');

    document.getElementById('explanation-container').innerHTML = `
        <div class="bg-slate-950 p-4 rounded-xl border border-slate-800 text-slate-500 italic flex items-center justify-center col-span-2 min-h-[140px] text-center">
            Initiate an audio intelligence analysis or upload a recording to render diagnostic XAI findings.
        </div>
    `;

    if (radarChart) {
        radarChart.data.datasets[0].data = [0, 0, 0, 0, 0];
        radarChart.update();
    }
    if (probChart) {
        probChart.data.datasets[0].data = [0, 0, 0];
        probChart.update();
    }
}

function exportClinicalReport() {
    document.getElementById('print-date').innerText = new Date().toLocaleString();
    window.print();
}

switchInputTab('mic');