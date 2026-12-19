import os
import cv2
import tempfile
import numpy as np
from collections import Counter

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    DEEPFACE_IMPORT_ERROR = ""
except Exception as e:
    DeepFace = None
    DEEPFACE_AVAILABLE = False
    DEEPFACE_IMPORT_ERROR = str(e)


def _map_age_group(age):
    if age <= 0:
        return "Unknown"
    elif age < 18:
        return "Adolescent (<18)"
    elif age <= 29:
        return "Young Adult (18–29)"
    elif age <= 49:
        return "Adult (30–49)"
    elif age <= 64:
        return "Middle-Aged (50–64)"
    else:
        return "Senior (65+)"


def _has_haar_face(frame_bgr):
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
        return len(faces) > 0
    except Exception:
        return False


def _analyze_single_frame(frame_bgr):
    if frame_bgr is None or frame_bgr.size == 0:
        return None, "Empty frame"

    if not DEEPFACE_AVAILABLE:
        return None, f"DeepFace unavailable: {DEEPFACE_IMPORT_ERROR}"

    last_err = "No face detected in frame"
    for enforce in (True, False):
        try:
            results = DeepFace.analyze(
                img_path=frame_bgr,
                actions=["emotion", "age", "gender"],
                enforce_detection=enforce,
                detector_backend="opencv",
                silent=True
            )
            if not results:
                continue

            if not enforce and not _has_haar_face(frame_bgr):
                return None, "No face detected in frame"

            face = results[0] if isinstance(results, list) else results
            dominant_emotion = str(face.get("dominant_emotion", "neutral"))
            emotion_scores = face.get("emotion", {}) or {}
            emotion_conf = round(float(emotion_scores.get(dominant_emotion, 0.0)), 1)
            estimated_age = int(round(float(face.get("age", 0))))
            dominant_gender = str(face.get("dominant_gender", "Unknown"))

            return {
                "emotion": dominant_emotion.capitalize(),
                "emotion_confidence": emotion_conf,
                "age": estimated_age,
                "gender": dominant_gender
            }, None

        except Exception as e:
            last_err = str(e)

    return None, f"Face analysis failed: {last_err}"


def analyze_visual_media(file_bytes, filename=""):
    if not file_bytes:
        return {"status": "not_provided", "face_detected": False}

    ext = os.path.splitext((filename or "").lower())[1]
    is_video = ext in [".mp4", ".webm", ".avi", ".mov", ".mkv"]

    temp_path = None
    try:
        suffix = ext if ext else (".mp4" if is_video else ".jpg")
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name

        frame_predictions = []
        last_reason = "No face detected"

        if is_video:
            cap = cv2.VideoCapture(temp_path)
            if not cap.isOpened():
                print(f"[Visual Analyzer] Could not open video file: {filename}")
                return {
                    "status": "video_decode_error",
                    "media_type": "Video",
                    "face_detected": False,
                    "note": f"Could not decode video ({filename}). Try .mp4 or attach a photo."
                }

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 0:
                sample_indices = np.linspace(
                    0, max(total_frames - 1, 0), num=min(5, total_frames), dtype=int
                )
                for idx in sample_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        pred, err = _analyze_single_frame(frame)
                        if pred:
                            frame_predictions.append(pred)
                        elif err:
                            last_reason = err
            else:
                grabbed = 0
                while grabbed < 5:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    pred, err = _analyze_single_frame(frame)
                    if pred:
                        frame_predictions.append(pred)
                    elif err:
                        last_reason = err
                    grabbed += 1
            cap.release()
            media_type = "Video"
        else:
            img = cv2.imread(temp_path)
            if img is None:
                print(f"[Visual Analyzer] Could not read image file: {filename}")
                return {
                    "status": "image_decode_error",
                    "media_type": "Photo",
                    "face_detected": False,
                    "note": f"Could not read image ({filename})."
                }
            pred, err = _analyze_single_frame(img)
            if pred:
                frame_predictions.append(pred)
            elif err:
                last_reason = err
            media_type = "Photo"

        if not frame_predictions:
            print(f"[Visual Analyzer] {media_type} ({filename}) -> {last_reason}")
            return {
                "status": "no_face_detected",
                "media_type": media_type,
                "face_detected": False,
                "note": f"{last_reason}; running 100% primary vocal assessment."
            }

        emotions = [p["emotion"] for p in frame_predictions]
        genders = [p["gender"] for p in frame_predictions]
        ages = [p["age"] for p in frame_predictions if p["age"] > 0]
        confs = [p["emotion_confidence"] for p in frame_predictions]

        dominant_emotion = Counter(emotions).most_common(1)[0][0]
        dominant_gender = Counter(genders).most_common(1)[0][0]
        avg_age = int(round(np.mean(ages))) if ages else 0
        avg_conf = round(float(np.mean(confs)), 1)

        flat_emotions = {"Sad", "Neutral", "Fear"}
        affect_cue = (
            "Subdued / Flat Facial Affect"
            if dominant_emotion in flat_emotions
            else "Active / Expressive Facial Affect"
        )

        result = {
            "status": "analyzed",
            "media_type": media_type,
            "face_detected": True,
            "frames_analyzed": len(frame_predictions),
            "dominant_expression": dominant_emotion,
            "expression_confidence": avg_conf,
            "affect_cue": affect_cue,
            "estimated_age": avg_age,
            "age_group": _map_age_group(avg_age),
            "estimated_gender": dominant_gender
        }
        print(f"[Visual Analyzer] Analyzed {media_type} ({filename}): {result}")
        return result

    except Exception as e:
        print(f"[Visual Analyzer] Unexpected error ({filename}): {e}")
        return {
            "status": "error_fallback",
            "face_detected": False,
            "note": f"Visual module error ({e}); using primary vocal model."
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass