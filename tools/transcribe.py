"""Whisper-small transcription (sherpa-onnx), chunks split at the quietest point every 18-24 s.

usage: python transcribe.py VO.wav MODELS_PARENT_DIR   (MODELS_PARENT_DIR/models/sherpa-onnx-whisper-small)
"""
import sys, sherpa_onnx, soundfile as sf, numpy as np, scipy.signal as ss
S = sys.argv[2]; M = S + "/models/sherpa-onnx-whisper-small/"
rec = sherpa_onnx.OfflineRecognizer.from_whisper(encoder=M + "small-encoder.int8.onnx", decoder=M + "small-decoder.int8.onnx",
                                                 tokens=M + "small-tokens.txt", language="en", task="transcribe", num_threads=4)
a, sr = sf.read(sys.argv[1], dtype="float32")
if a.ndim > 1: a = a.mean(1)
a = ss.resample_poly(a, 16000, sr).astype("float32"); sr = 16000
st = 0; out = []
while st < len(a):
    if len(a) - st < sr * 24: en = len(a)
    else:
        w = a[st + sr * 18:st + sr * 24]; e = np.convolve(w ** 2, np.ones(1600), "same"); en = st + sr * 18 + int(np.argmin(e))
    s = rec.create_stream(); s.accept_waveform(sr, a[st:en]); rec.decode_stream(s); out.append(s.result.text.strip()); st = en
print(" ".join(out))
