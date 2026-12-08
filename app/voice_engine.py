"""Voice engine — TTS and voice cloning using OpenVoice V2."""

import os
import sys
import shutil
import certifi
import torch
import numpy as np
from pathlib import Path

# Ensure SSL certificates resolve cleanly on macOS Python installs (e.g. for NLTK, Silero VAD, HF)
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

# Add OpenVoice and MeloTTS to path
OPENVOICE_DIR = Path(__file__).parent.parent / "OpenVoice"
if str(OPENVOICE_DIR) not in sys.path:
    sys.path.insert(0, str(OPENVOICE_DIR))

MELOTTS_DIR = Path(__file__).parent.parent / "MeloTTS"
if MELOTTS_DIR.exists() and str(MELOTTS_DIR) not in sys.path:
    sys.path.insert(0, str(MELOTTS_DIR))

VOICES_DIR = Path("voices")
VOICES_DIR.mkdir(exist_ok=True)

AUDIO_OUTPUT_DIR = Path("audio_output")
AUDIO_OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Lazy-loaded models
_tone_converter = None
_base_speaker_tts = None
_source_se = None
_stt_model = None


def _get_checkpoint_dir():
    """Get or download OpenVoice V2 checkpoints."""
    ckpt_dir = OPENVOICE_DIR / "checkpoints_v2"
    if not ckpt_dir.exists():
        # Download checkpoints from HuggingFace
        print("Downloading OpenVoice V2 checkpoints...")
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="myshell-ai/OpenVoiceV2",
            local_dir=str(ckpt_dir),
        )
    return ckpt_dir


def get_tone_converter():
    """Lazy-load the ToneColorConverter model."""
    global _tone_converter
    if _tone_converter is None:
        from openvoice.api import ToneColorConverter

        ckpt_dir = _get_checkpoint_dir()
        converter_path = ckpt_dir / "converter"
        _tone_converter = ToneColorConverter(
            str(converter_path / "config.json"), device=DEVICE
        )
        _tone_converter.load_ckpt(str(converter_path / "checkpoint.pth"))
        print(f"ToneColorConverter loaded on {DEVICE}")
    return _tone_converter


def _ensure_unidic_dicdir():
    """Fallback to unidic-lite if full unidic dictionary was not downloaded."""
    try:
        import unidic
        if not (Path(unidic.DICDIR) / "mecabrc").exists():
            import unidic_lite
            unidic.DICDIR = unidic_lite.DICDIR
    except ImportError:
        pass


def _ensure_nltk_data():
    """Ensure required NLTK datasets for MeloTTS English G2P are available."""
    import nltk

    required = [
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("corpora/cmudict", "cmudict"),
    ]
    for resource_path, pkg in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(pkg, quiet=True)


def _decode_audio_with_pyav(audio_path: str, target_sr: int = 16000) -> tuple:
    """Decode WAV via soundfile or any container/codec via PyAV into mono float32 numpy array."""
    import soundfile as sf

    try:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if sr != target_sr and data.size > 0:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        if data.size > 0:
            return data.astype(np.float32), target_sr
    except Exception:
        pass

    import av

    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=target_sr
    )
    chunks = []
    with av.open(audio_path) as container:
        audio_stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(audio_stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray()[0])
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray()[0])

    if not chunks:
        raise ValueError(f"No audio frames found in {audio_path}")
    return np.concatenate(chunks).astype(np.float32), target_sr


def _ensure_pcm_wav(src_path: str, dst_path: str):
    """Convert any uploaded audio file (mp3, m4a, ogg, flac, wav) to PCM WAV."""
    import soundfile as sf

    try:
        samples, sr = _decode_audio_with_pyav(src_path, target_sr=24000)
        sf.write(dst_path, samples, sr, subtype="PCM_16")
    except Exception:
        shutil.copy2(src_path, dst_path)


def _patch_whisper_load_audio_if_needed():
    """Patch whisper.load_audio to use PyAV when system ffmpeg CLI is unavailable."""
    if shutil.which("ffmpeg") is not None:
        return

    import whisper.audio

    if getattr(whisper.audio.load_audio, "_pyav_patched", False):
        return

    def _load_audio_pyav(file: str, sr: int = 16000) -> np.ndarray:
        samples, _ = _decode_audio_with_pyav(file, target_sr=sr)
        return samples

    _load_audio_pyav._pyav_patched = True
    whisper.audio.load_audio = _load_audio_pyav
    whisper.load_audio = _load_audio_pyav


def _patch_torch_hub_for_silero():
    """Avoid interactive stdin trust prompt when whisper_timestamped loads silero-vad."""
    if getattr(torch.hub.load, "_silero_patched", False):
        return

    orig_load = torch.hub.load

    def _hub_load_silero(repo_or_dir, model, *args, **kwargs):
        if isinstance(repo_or_dir, str) and repo_or_dir.startswith("snakers4/silero-vad"):
            kwargs["trust_repo"] = True
            kwargs["skip_validation"] = True
        return orig_load(repo_or_dir, model, *args, **kwargs)

    _hub_load_silero._silero_patched = True
    torch.hub.load = _hub_load_silero


def get_base_tts():
    """Lazy-load the MeloTTS base speaker model."""
    global _base_speaker_tts, _source_se
    if _base_speaker_tts is None:
        try:
            _ensure_unidic_dicdir()
            _ensure_nltk_data()
            from melo.api import TTS as MeloTTS

            _base_speaker_tts = MeloTTS(language="EN", device=DEVICE)
            # Get the Indian English source speaker embedding from the base model
            ckpt_dir = _get_checkpoint_dir()
            _source_se = torch.load(
                str(ckpt_dir / "base_speakers" / "ses" / "en-india.pth"),
                map_location=DEVICE,
                weights_only=True,
            )
            print(f"MeloTTS loaded on {DEVICE}")
        except ImportError:
            # Fallback: use gTTS if MeloTTS isn't installed
            _base_speaker_tts = "gtts_fallback"
            print("MeloTTS not available, using gTTS fallback")
    return _base_speaker_tts, _source_se


def generate_speech(text: str, voice_name: str = None) -> str:
    """
    Generate speech from text.

    If voice_name is provided, applies voice cloning using that profile.
    Returns the path to the generated audio file.
    """
    import uuid

    output_id = str(uuid.uuid4())[:8]

    base_tts, source_se = get_base_tts()

    # Step 1: Generate base speech
    base_audio_path = str(AUDIO_OUTPUT_DIR / f"base_{output_id}.wav")

    if base_tts == "gtts_fallback":
        # Fallback to gTTS
        from gtts import gTTS

        tts = gTTS(text=text, lang="en", tld="co.in")
        tts.save(base_audio_path)

        if voice_name is None:
            return base_audio_path
    else:
        # Use MeloTTS (Indian English base speaker)
        speaker_ids = base_tts.hps.data.spk2id
        speaker_key = "EN_INDIA" if "EN_INDIA" in speaker_ids else list(speaker_ids.keys())[0]
        speaker_id = speaker_ids[speaker_key]
        base_tts.tts_to_file(text, speaker_id, base_audio_path, speed=1.0)

    # Step 2: If no voice cloning requested, return base audio
    if voice_name is None:
        return base_audio_path

    # Step 3: Apply voice cloning via ToneColorConverter
    voice_dir = VOICES_DIR / voice_name
    embed_path = voice_dir / "speaker_embed.npy"

    if not embed_path.exists():
        raise ValueError(f"Voice profile '{voice_name}' not found.")

    target_se = torch.tensor(np.load(str(embed_path))).to(DEVICE)
    converter = get_tone_converter()

    cloned_audio_path = str(AUDIO_OUTPUT_DIR / f"cloned_{output_id}.wav")

    converter.convert(
        audio_src_path=base_audio_path,
        src_se=source_se,
        tgt_se=target_se,
        output_path=cloned_audio_path,
        message="@MyShell",
    )

    # Clean up base audio
    if os.path.exists(base_audio_path):
        os.remove(base_audio_path)

    return cloned_audio_path


def _sanitize_voice_name(name: str) -> str:
    """Validate and clean a voice profile name."""
    cleaned = name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or cleaned in (".", ".."):
        raise ValueError("Invalid voice profile name.")
    return cleaned


def train_voice(name: str, audio_paths) -> dict:
    """
    Create or update a voice profile from one or more reference audio files.

    Stores normalized samples under voices/<name>/samples/ so multiple clips
    (uploaded together or added over time) are combined into one averaged
    speaker embedding.
    """
    import uuid
    import soundfile as sf
    from glob import glob

    _patch_whisper_load_audio_if_needed()
    _patch_torch_hub_for_silero()
    from openvoice.se_extractor import split_audio_vad

    clean_name = _sanitize_voice_name(name)
    if isinstance(audio_paths, (str, Path)):
        audio_paths = [str(audio_paths)]

    if not audio_paths:
        raise ValueError("At least one audio file is required.")

    voice_dir = VOICES_DIR / clean_name
    samples_dir = voice_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Migrate legacy single reference.wav if upgrading an existing profile
    legacy_ref = voice_dir / "reference.wav"
    if legacy_ref.exists() and not any(samples_dir.glob("*.wav")):
        shutil.move(str(legacy_ref), str(samples_dir / "sample_legacy.wav"))

    # Normalize and save each new audio sample into samples/
    for audio_path in audio_paths:
        sample_id = str(uuid.uuid4())[:8]
        dst_path = samples_dir / f"sample_{sample_id}.wav"
        _ensure_pcm_wav(str(audio_path), str(dst_path))

    # Run VAD segmentation across all stored samples for this profile
    sample_files = sorted(samples_dir.glob("*.wav"))
    all_segs = []
    for sample_wav in sample_files:
        try:
            wavs_folder = split_audio_vad(
                str(sample_wav),
                audio_name=sample_wav.stem,
                target_dir=str(voice_dir),
            )
            all_segs.extend(sorted(glob(f"{wavs_folder}/*.wav")))
        except AssertionError:
            # Clip had < 5s of active speech; include directly if >= 1s
            info = sf.info(str(sample_wav))
            if info.duration >= 1.0:
                all_segs.append(str(sample_wav))

    if not all_segs:
        raise ValueError("No usable speech found in the uploaded audio samples.")

    # Average speaker embeddings across all speech segments from all samples
    converter = get_tone_converter()
    target_se = converter.extract_se(all_segs, se_save_path=str(voice_dir / "se.pth"))

    # Save embedding as numpy array
    np.save(str(voice_dir / "speaker_embed.npy"), target_se.cpu().numpy())

    return {
        "name": clean_name,
        "sample_count": len(sample_files),
        "segments_used": len(all_segs),
        "status": "trained",
    }


def list_voices() -> list:
    """List all available voice profiles."""
    voices = []
    for voice_dir in sorted(VOICES_DIR.iterdir()):
        if voice_dir.is_dir() and (voice_dir / "speaker_embed.npy").exists():
            samples_dir = voice_dir / "samples"
            if samples_dir.exists():
                sample_count = len(list(samples_dir.glob("*.wav")))
            elif (voice_dir / "reference.wav").exists():
                sample_count = 1
            else:
                sample_count = 1
            voices.append({
                "name": voice_dir.name,
                "has_embedding": True,
                "sample_count": sample_count,
            })
    return voices


_stt_device = None


def _register_torch_cuda_dlls():
    """Ensure PyTorch's bundled CUDA DLL directory is searchable on Windows."""
    if os.name == "nt" and torch.cuda.is_available():
        torch_lib = Path(torch.__file__).parent / "lib"
        if torch_lib.exists():
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(torch_lib))
                except OSError:
                    pass


def get_stt_model(force_cpu: bool = False):
    """Lazy-load faster-whisper STT model on GPU when available, else CPU."""
    global _stt_model, _stt_device
    if _stt_model is None or (force_cpu and _stt_device != "cpu"):
        from faster_whisper import WhisperModel

        use_cuda = (not force_cpu) and torch.cuda.is_available()
        if use_cuda:
            _register_torch_cuda_dlls()
            try:
                _stt_model = WhisperModel("base", device="cuda", compute_type="float16")
                _stt_device = "cuda"
                print("faster-whisper (base) loaded on cuda (float16)")
                return _stt_model
            except Exception as exc:
                print(f"faster-whisper CUDA init failed ({exc}), falling back to cpu")

        _stt_model = WhisperModel("base", device="cpu", compute_type="int8")
        _stt_device = "cpu"
        print("faster-whisper (base) loaded on cpu")
    return _stt_model


def transcribe_audio(audio_path: str) -> str:
    """Transcribe a recorded audio clip to text using faster-whisper."""
    samples, _ = _decode_audio_with_pyav(audio_path, target_sr=16000)
    if samples.size == 0:
        return ""
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        return ""
    if peak < 0.2:
        samples = (samples * min(0.5 / peak, 10.0)).astype(np.float32)

    model = get_stt_model()
    try:
        segments, _ = model.transcribe(
            samples,
            language="en",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    except Exception as exc:
        if _stt_device == "cuda":
            print(f"faster-whisper CUDA transcription failed ({exc}), falling back to cpu")
            model = get_stt_model(force_cpu=True)
            segments, _ = model.transcribe(
                samples,
                language="en",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        raise


def delete_voice(name: str) -> bool:
    """Delete a voice profile."""
    clean_name = _sanitize_voice_name(name)
    voice_dir = VOICES_DIR / clean_name
    if voice_dir.exists():
        shutil.rmtree(str(voice_dir))
        return True
    return False
