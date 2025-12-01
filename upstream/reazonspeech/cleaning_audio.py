"""
Audio cleaning utilities for removing noise and extracting 
clean speech.
"""

import numpy as np
import torch
import torchaudio
from typing import Tuple, Optional
import noisereduce as nr
from scipy import signal
from pathlib import Path
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d

# Lazy-loaded models
_vad_model = None
_sepformer_model = None
_device = None


def _get_device():
    """
    Get the best available device for inference.

    Returns
    -------
    torch.device
        CUDA device if available, otherwise CPU.
    """
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def _get_vad_model():
    """
    Get cached Silero VAD model.

    Returns
    -------
    torch.nn.Module
        Cached VAD model.
    """
    global _vad_model
    if _vad_model is None:
        from silero_vad import load_silero_vad
        _vad_model = load_silero_vad()
    return _vad_model


def _get_sepformer_model():
    """
    Get cached SpeechBrain SepFormer model.

    Returns
    -------
    SepformerSeparation
        Cached speech enhancement model.
    """
    global _sepformer_model
    if _sepformer_model is None:
        from speechbrain.inference import SepformerSeparation
        _sepformer_model = SepformerSeparation.from_hparams(
            source="speechbrain/sepformer-wham16k-enhancement",
            savedir="pretrained_models/sepformer-wham16k-enhancement",
            run_opts={"device": str(_get_device())}
        )
    return _sepformer_model


def reduce_noise(
    audio: np.ndarray,
    sr: int,
    noise_profile: Optional[np.ndarray] = None,
    prop_decrease: float = 0.8,
    stationary: bool = True
) -> np.ndarray:
    """
    Reduce noise from audio using spectral gating.

    Parameters
    ----------
    audio : np.ndarray
        Input audio waveform.
    sr : int
        Sample rate of the audio.
    noise_profile : np.ndarray, optional
        Noise profile to use for reduction. If None, uses
        stationary noise reduction.
    prop_decrease : float, default=0.8
        Proportion of noise to reduce (0.0 to 1.0).
        Lower values preserve more audio quality.
    stationary : bool, default=True
        Whether to use stationary noise reduction.

    Returns
    -------
    np.ndarray
        Noise-reduced audio.
    """
    reduced = nr.reduce_noise(
        y=audio,
        sr=sr,
        y_noise=noise_profile,
        prop_decrease=prop_decrease,
        stationary=stationary
    )
    return reduced


def apply_crossfade(
    segments: list,
    audio: torch.Tensor,
    crossfade_ms: float = 10.0,
    sr: int = 16000
) -> torch.Tensor:
    """
    Concatenate audio segments with crossfade to avoid clicks.

    Parameters
    ----------
    segments : list
        List of tuples (start_sample, end_sample).
    audio : torch.Tensor
        Full audio tensor.
    crossfade_ms : float, default=10.0
        Crossfade duration in milliseconds.
    sr : int, default=16000
        Sample rate.

    Returns
    -------
    torch.Tensor
        Concatenated audio with crossfades.
    """
    if not segments:
        return audio

    crossfade_samples = int(crossfade_ms * sr / 1000)
    crossfade_samples = max(crossfade_samples, 1)

    result_parts = []

    for i, (start, end) in enumerate(segments):
        segment = audio[start:end].clone()

        # Apply fade-in to first segment or all segments
        if len(segment) > crossfade_samples * 2:
            fade_in = torch.linspace(0, 1, crossfade_samples)
            segment[:crossfade_samples] *= fade_in

            # Apply fade-out
            fade_out = torch.linspace(1, 0, crossfade_samples)
            segment[-crossfade_samples:] *= fade_out

        result_parts.append(segment)

    # Add small silence between segments to prevent clicking
    silence = torch.zeros(int(sr * 0.01))  # 10ms silence
    result = []
    for i, part in enumerate(result_parts):
        result.append(part)
        if i < len(result_parts) - 1:
            result.append(silence)

    return torch.cat(result)


def apply_spectral_subtraction(
    audio: np.ndarray,
    sr: int,
    alpha: float = 1.0,
    beta: float = 0.02,
    frame_len_ms: float = 25.0,
    frame_shift_ms: float = 10.0
) -> np.ndarray:
    """
    Apply spectral subtraction for noise reduction.

    Parameters
    ----------
    audio : np.ndarray
        Input audio waveform.
    sr : int
        Sample rate.
    alpha : float, default=1.0
        Over-subtraction factor. Lower values preserve more
        speech quality.
    beta : float, default=0.02
        Spectral floor parameter to prevent musical noise.
    frame_len_ms : float, default=25.0
        Frame length in milliseconds.
    frame_shift_ms : float, default=10.0
        Frame shift in milliseconds.

    Returns
    -------
    np.ndarray
        Denoised audio.
    """

    n_fft = int(frame_len_ms * sr / 1000)
    hop_length = int(frame_shift_ms * sr / 1000)

    # Pad audio to avoid boundary artifacts
    pad_len = n_fft
    audio_padded = np.pad(audio, (pad_len, pad_len), mode='reflect')

    f, t, stft = signal.stft(
        audio_padded,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window='hann'
    )
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    frame_energy = np.sum(magnitude ** 2, axis=0)
    energy_threshold = np.percentile(frame_energy, 15)
    noise_frames = frame_energy < energy_threshold

    if np.sum(noise_frames) > 0:
        noise_spectrum = np.mean(
            magnitude[:, noise_frames],
            axis=1,
            keepdims=True
        )
    else:
        noise_spectrum = np.min(magnitude, axis=1, keepdims=True)

    freq_weights = np.linspace(0.5, 1.0, magnitude.shape[0])
    freq_weights = freq_weights.reshape(-1, 1)
    adaptive_alpha = alpha * freq_weights

    enhanced_mag = magnitude - adaptive_alpha * noise_spectrum
    enhanced_mag = np.maximum(enhanced_mag, beta * magnitude)

    enhanced_mag = median_filter(enhanced_mag, size=(1, 3))

    enhanced_stft = enhanced_mag * np.exp(1j * phase)
    _, enhanced = signal.istft(
        enhanced_stft,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window='hann'
    )

    # Remove padding
    enhanced = enhanced[pad_len:pad_len + len(audio)]

    return enhanced


def apply_wiener_filter(
    audio: np.ndarray,
    sr: int,
    noise_power: Optional[float] = None,
    frame_len_ms: float = 25.0,
    frame_shift_ms: float = 10.0
) -> np.ndarray:
    """
    Apply Wiener filter for speech enhancement.

    Parameters
    ----------
    audio : np.ndarray
        Input audio waveform.
    sr : int
        Sample rate.
    noise_power : float, optional
        Estimated noise power. If None, estimated from audio.
    frame_len_ms : float, default=25.0
        Frame length in milliseconds.
    frame_shift_ms : float, default=10.0
        Frame shift in milliseconds.

    Returns
    -------
    np.ndarray
        Filtered audio.
    """

    n_fft = int(frame_len_ms * sr / 1000)
    hop_length = int(frame_shift_ms * sr / 1000)

    # Pad audio to avoid boundary artifacts
    pad_len = n_fft
    audio_padded = np.pad(audio, (pad_len, pad_len), mode='reflect')

    f, t, stft = signal.stft(
        audio_padded,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window='hann'
    )
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    frame_energy = np.sum(magnitude ** 2, axis=0)
    energy_threshold = np.percentile(frame_energy, 20)
    noise_frames = frame_energy < energy_threshold

    if np.sum(noise_frames) > 0:
        noise_spectrum = np.mean(
            magnitude[:, noise_frames] ** 2,
            axis=1,
            keepdims=True
        )
    else:
        noise_spectrum = np.mean(
            magnitude[:, :max(1, magnitude.shape[1] // 10)] ** 2,
            axis=1,
            keepdims=True
        )

    signal_power = magnitude ** 2
    wiener_gain = signal_power / (signal_power + noise_spectrum + 1e-10)
    wiener_gain = np.maximum(wiener_gain, 0.1)

    wiener_gain = uniform_filter1d(wiener_gain, size=3, axis=1)

    enhanced_mag = magnitude * wiener_gain
    enhanced_stft = enhanced_mag * np.exp(1j * phase)

    _, enhanced = signal.istft(
        enhanced_stft,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window='hann'
    )

    # Remove padding
    enhanced = enhanced[pad_len:pad_len + len(audio)]

    return enhanced


def enhance_speech_speechbrain(
    audio: torch.Tensor,
    sr: int,
    chunk_duration_s: float = 30.0
) -> torch.Tensor:
    """
    Enhance speech using SpeechBrain speech enhancement model.

    This model is specifically trained to extract speech from
    noisy environments, including music and multiple speakers.

    Parameters
    ----------
    audio : torch.Tensor
        Input audio tensor.
    sr : int
        Sample rate.
    chunk_duration_s : float, default=30.0
        Duration of each chunk in seconds for processing long audio.

    Returns
    -------
    torch.Tensor
        Enhanced speech tensor.
    """
    model = _get_sepformer_model()
    device = _get_device()

    if audio.dim() > 1 and audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0)

    # Resample if needed
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000).to(device)
        audio = audio.to(device)
        audio = resampler(audio)
        audio = audio.cpu()

    # Process in chunks to handle long audio and reduce memory usage
    chunk_samples = int(chunk_duration_s * 16000)
    audio_length = audio.shape[0]

    if audio_length <= chunk_samples:
        # Short audio: process directly
        audio = audio.to(device)
        with torch.no_grad():
            enhanced = model.separate_batch(audio.unsqueeze(0))
            enhanced = enhanced[:, :, 0].squeeze()
        return enhanced.cpu()

    # Long audio: process in overlapping chunks
    overlap_samples = int(0.5 * 16000)  # 0.5s overlap
    step_samples = chunk_samples - overlap_samples

    enhanced_chunks = []
    for start in range(0, audio_length, step_samples):
        end = min(start + chunk_samples, audio_length)
        chunk = audio[start:end].to(device)

        with torch.no_grad():
            enhanced_chunk = model.separate_batch(chunk.unsqueeze(0))
            enhanced_chunk = enhanced_chunk[:, :, 0].squeeze()

        enhanced_chunks.append((start, end, enhanced_chunk.cpu()))

        # Stop if we've reached the end
        if end >= audio_length:
            break

    # Merge chunks with crossfade
    enhanced = torch.zeros(audio_length)
    weights = torch.zeros(audio_length)

    for start, end, chunk in enhanced_chunks:
        chunk_len = end - start
        # Create linear fade weights
        fade = torch.ones(chunk_len)
        if start > 0:
            fade_in_len = min(overlap_samples, chunk_len // 2)
            fade[:fade_in_len] = torch.linspace(0, 1, fade_in_len)
        if end < audio_length:
            fade_out_len = min(overlap_samples, chunk_len // 2)
            fade[-fade_out_len:] = torch.linspace(1, 0, fade_out_len)

        enhanced[start:end] += chunk * fade
        weights[start:end] += fade

    # Normalize by weights
    weights = torch.clamp(weights, min=1e-8)
    enhanced = enhanced / weights

    return enhanced


def detect_speech_segments(
    audio: torch.Tensor,
    sr: int,
    threshold: float = 0.3,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100
) -> list:
    """
    Detect speech segments using voice activity detection.

    Parameters
    ----------
    audio : torch.Tensor
        Input audio tensor.
    sr : int
        Sample rate.
    threshold : float, default=0.5
        Speech probability threshold.
    min_speech_duration_ms : int, default=250
        Minimum speech segment duration in milliseconds.
    min_silence_duration_ms : int, default=100
        Minimum silence duration between speech segments.

    Returns
    -------
    list
        List of tuples (start_sample, end_sample) for
        speech segments.
    """
    from silero_vad import get_speech_timestamps

    vad_model = _get_vad_model()
    speech_timestamps = get_speech_timestamps(
        audio,
        vad_model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms
    )

    segments = [(ts['start'], ts['end']) for ts in speech_timestamps]
    return segments


def apply_formant_enhancement(
    audio: np.ndarray,
    sr: int,
    gain_db: float = 3.0,
    low_freq: float = 300.0,
    high_freq: float = 3400.0
) -> np.ndarray:
    """
    Enhance formant frequencies to improve speech intelligibility.

    Parameters
    ----------
    audio : np.ndarray
        Input audio waveform.
    sr : int
        Sample rate.
    gain_db : float, default=3.0
        Gain to apply to formant region in dB.
    low_freq : float, default=300.0
        Lower frequency bound for formant region in Hz.
    high_freq : float, default=3400.0
        Upper frequency bound for formant region in Hz.

    Returns
    -------
    np.ndarray
        Enhanced audio.
    """
    nyquist = sr / 2
    low_normalized = low_freq / nyquist
    high_normalized = high_freq / nyquist

    low_normalized = max(min(low_normalized, 0.99), 0.01)
    high_normalized = max(min(high_normalized, 0.99), 0.01)

    if low_normalized >= high_normalized:
        return audio

    # Design bandpass filter for formant region
    b_bp, a_bp = signal.butter(
        2,
        [low_normalized, high_normalized],
        btype='band'
    )
    formant_band = signal.filtfilt(b_bp, a_bp, audio)

    # Apply gain to formant band
    gain_linear = 10 ** (gain_db / 20)
    enhanced = audio + formant_band * (gain_linear - 1)

    # Normalize to prevent clipping
    max_val = np.max(np.abs(enhanced))
    if max_val > 1.0:
        enhanced = enhanced / max_val

    return enhanced


def apply_adaptive_eq(
    audio: np.ndarray,
    sr: int,
    target_curve: str = 'speech'
) -> np.ndarray:
    """
    Apply adaptive equalization based on target frequency response.

    Parameters
    ----------
    audio : np.ndarray
        Input audio waveform.
    sr : int
        Sample rate.
    target_curve : str, default='speech'
        Target equalization curve. Options: 'speech', 'flat'.

    Returns
    -------
    np.ndarray
        Equalized audio.
    """
    n_fft = 2048
    hop_length = 512

    pad_len = n_fft
    audio_padded = np.pad(audio, (pad_len, pad_len), mode='reflect')

    freqs, _, stft = signal.stft(
        audio_padded,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window='hann'
    )
    magnitude = np.abs(stft)
    phase = np.angle(stft)

    # Calculate average spectrum
    avg_spectrum = np.mean(magnitude, axis=1)

    # Define target spectrum for speech
    if target_curve == 'speech':
        # Speech-optimized curve: boost 1-4kHz, roll off highs
        target = np.ones_like(freqs)
        for i, f in enumerate(freqs):
            if f < 100:
                target[i] = 0.5
            elif f < 300:
                target[i] = 0.8
            elif f < 1000:
                target[i] = 1.0
            elif f < 4000:
                target[i] = 1.2
            elif f < 8000:
                target[i] = 0.9
            else:
                target[i] = 0.6
    else:
        target = np.ones_like(freqs)

    # Calculate correction gain
    correction = target / (avg_spectrum + 1e-10)
    correction = np.clip(correction, 0.5, 2.0)
    correction = correction.reshape(-1, 1)

    # Smooth correction curve
    correction = gaussian_filter1d(correction.flatten(), sigma=5)
    correction = correction.reshape(-1, 1)

    enhanced_mag = magnitude * correction
    enhanced_stft = enhanced_mag * np.exp(1j * phase)

    _, enhanced = signal.istft(
        enhanced_stft,
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        window='hann'
    )

    return enhanced[pad_len:pad_len + len(audio)]


def clean_and_extract_speech(
    audio_path: str,
    apply_noise_reduction: bool = False,
    apply_vad: bool = False,
    apply_wiener: bool = False,
    apply_spectral_sub: bool = False,
    apply_formant_enhance: bool = False,
    apply_adaptive_equalization: bool = False,
    merge_segments: bool = True,
    noise_reduction_strength: float = 0.8,
    crossfade_ms: float = 30.0,
    chunk_duration_s: float = 30.0,
) -> Tuple[np.ndarray, int]:
    """
    Clean audio and extract speech using source separation.

    Parameters
    ----------
    audio_path : str
        Path to input audio file.
    apply_noise_reduction : bool, default=False
        Whether to apply additional noise reduction.
    apply_vad : bool, default=False
        Whether to apply voice activity detection.
    apply_wiener : bool, default=False
        Whether to apply Wiener filtering.
    apply_spectral_sub : bool, default=False
        Whether to apply spectral subtraction.
    apply_formant_enhance : bool, default=False
        Whether to apply formant enhancement.
    apply_adaptive_equalization : bool, default=False
        Whether to apply adaptive equalization.
    merge_segments : bool, default=True
        Whether to merge detected speech segments.
    noise_reduction_strength : float, default=0.8
        Strength of noise reduction (0.0 to 1.0).
    crossfade_ms : float, default=30.0
        Crossfade duration in milliseconds.
    chunk_duration_s : float, default=30.0
        Duration of each chunk in seconds for processing long audio.

    Returns
    -------
    Tuple[np.ndarray, int]
        Cleaned audio array and sample rate.
    """
    waveform, sr = torchaudio.load(audio_path)

    if waveform.shape[0] > 1:
        waveform_mono = torch.mean(waveform, dim=0, keepdim=True)
    else:
        waveform_mono = waveform

    enhanced = waveform_mono.squeeze()

    enhanced = enhance_speech_speechbrain(
        enhanced, sr, chunk_duration_s=chunk_duration_s
    )
    sr = 16000

    enhanced_np = enhanced.numpy()

    if apply_spectral_sub:
        enhanced_np = apply_spectral_subtraction(enhanced_np, sr)

    if apply_wiener:
        enhanced_np = apply_wiener_filter(enhanced_np, sr)

    if apply_noise_reduction:
        enhanced_np = reduce_noise(
            enhanced_np,
            sr,
            prop_decrease=noise_reduction_strength,
            stationary=False
        )

    if apply_formant_enhance:
        enhanced_np = apply_formant_enhancement(enhanced_np, sr)

    if apply_adaptive_equalization:
        enhanced_np = apply_adaptive_eq(enhanced_np, sr)

    enhanced = torch.from_numpy(enhanced_np).float()

    if apply_vad:
        segments = detect_speech_segments(enhanced, sr)

        if segments:
            if merge_segments:
                cleaned_audio = apply_crossfade(
                    segments, enhanced, crossfade_ms=crossfade_ms, sr=sr
                )
            else:
                longest_segment = max(segments, key=lambda x: x[1] - x[0])
                start, end = longest_segment
                cleaned_audio = enhanced[start:end]
        else:
            cleaned_audio = enhanced
    else:
        cleaned_audio = enhanced

    max_val = torch.max(torch.abs(cleaned_audio))
    if max_val > 0:
        cleaned_audio = cleaned_audio / (max_val * 1.05)

    return cleaned_audio.unsqueeze(0).numpy(), sr


if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(
        description="Clean audio and extract speech."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Input audio file path."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. If None, saves to current directory."
    )
    parser.add_argument(
        "--noise-reduction",
        action="store_true",
        help="Enable noise reduction (disabled by default)."
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Enable voice activity detection (disabled by default)."
    )
    parser.add_argument(
        "--wiener",
        action="store_true",
        help="Enable Wiener filter."
    )
    parser.add_argument(
        "--spectral-sub",
        action="store_true",
        help="Enable spectral subtraction."
    )
    parser.add_argument(
        "--formant-enhance",
        action="store_true",
        help="Enable formant enhancement."
    )
    parser.add_argument(
        "--adaptive-eq",
        action="store_true",
        help="Enable adaptive equalization."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Enable all processing options."
    )
    parser.add_argument(
        "--noise-strength",
        type=float,
        default=0.8,
        help="Noise reduction strength (0.0 to 1.0)."
    )
    parser.add_argument(
        "--crossfade-ms",
        type=float,
        default=30.0,
        help="Crossfade duration in milliseconds."
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(".")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / input_path.name

    # Determine processing options
    if args.all:
        use_noise_reduction = True
        use_vad = True
        use_wiener = True
        use_spectral_sub = True
        use_formant_enhance = True
        use_adaptive_eq = True
    else:
        use_noise_reduction = args.noise_reduction
        use_vad = args.vad
        use_wiener = args.wiener
        use_spectral_sub = args.spectral_sub
        use_formant_enhance = args.formant_enhance
        use_adaptive_eq = args.adaptive_eq

    print(f"Input: {input_path}")
    print(f"Output: {output_file}")
    print("")
    print("=== Processing Options ===")
    print(f"Noise reduction: {use_noise_reduction}")
    print(f"VAD: {use_vad}")
    print(f"Wiener filter: {use_wiener}")
    print(f"Spectral subtraction: {use_spectral_sub}")
    print(f"Formant enhancement: {use_formant_enhance}")
    print(f"Adaptive EQ: {use_adaptive_eq}")
    print("")

    cleaned, sr = clean_and_extract_speech(
        str(input_path),
        apply_noise_reduction=use_noise_reduction,
        apply_vad=use_vad,
        apply_wiener=use_wiener,
        apply_spectral_sub=use_spectral_sub,
        apply_formant_enhance=use_formant_enhance,
        apply_adaptive_equalization=use_adaptive_eq,
        noise_reduction_strength=args.noise_strength,
        crossfade_ms=args.crossfade_ms,
    )

    print(f"Cleaned audio shape: {cleaned.shape}")
    print(f"Sample rate: {sr}")
    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(output_file, torch.from_numpy(
            cleaned), sr)
        print(f"Saved to: {output_file}")
