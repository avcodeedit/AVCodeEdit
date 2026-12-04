"""Probe and decode local media without replacing benchmark inputs."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import subprocess

FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')
FFPROBE = os.environ.get('FFPROBE', 'ffprobe')


def probe(path):
    path = Path(path)
    result = subprocess.run([FFPROBE, '-v', 'error', '-show_streams', '-show_format',
                             '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    raw = json.loads(result.stdout)
    video = next((s for s in raw['streams'] if s['codec_type'] == 'video'), None)
    if video is None:
        raise ValueError('No video stream')
    rate = video.get('avg_frame_rate') or video.get('r_frame_rate') or '0/1'
    numerator, denominator = (float(v) for v in rate.split('/')) if '/' in rate else (float(rate), 1.)
    fps = numerator / denominator if denominator else 0.
    duration = float(raw['format'].get('duration') or video.get('duration') or 0)
    if not math.isfinite(duration) or duration <= 0 or fps <= 0:
        raise ValueError('Invalid video duration or frame rate')
    count = video.get('nb_frames')
    if count in (None, 'N/A', '0'):
        counted = subprocess.run([FFPROBE, '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(path)],
            capture_output=True, text=True, check=True)
        count = json.loads(counted.stdout)['streams'][0]['nb_read_frames']
    return dict(duration_s=duration, fps=fps, frame_count=int(count),
                width=int(video['width']), height=int(video['height']), bytes=path.stat().st_size,
                has_audio=any(s['codec_type'] == 'audio' for s in raw['streams']))


def decode_audio(video, output, sample_rate=16000):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, '-v', 'error', '-nostdin', '-y', '-threads', '1', '-i', str(video),
        '-map', '0:a:0', '-vn', '-ac', '1', '-ar', str(sample_rate), '-c:a', 'pcm_f32le', str(output)],
        capture_output=True, check=True)
    return output


def exact_silence(video):
    """Check original channels; a zero mono downmix alone is insufficient."""
    result = subprocess.run([FFMPEG, '-hide_banner', '-nostdin', '-threads', '1', '-i', str(video),
        '-map', '0:a:0', '-vn', '-af', 'astats=metadata=0:reset=0', '-f', 'null', '-'],
        capture_output=True, text=True, check=True)
    peaks = [line.split('Peak level dB:', 1)[1].strip()
             for line in result.stderr.splitlines() if 'Peak level dB:' in line]
    if not peaks:
        raise ValueError('Audio channel peaks were not reported')
    return all(peak == '-inf' for peak in peaks)


def frame_indices(meta):
    fps, duration, n = float(meta['fps']), float(meta['duration_s']), int(meta['frame_count'])
    if not math.isfinite(fps) or not math.isfinite(duration) or fps <= 0 or duration <= 0 or n < 1:
        raise ValueError('Invalid metadata for 1 FPS sampling')
    return sorted({min(n - 1, int(math.floor(second * fps + .5))) for second in range(math.ceil(duration))})


def sample_frames(video, indices, fallback_meta=None):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(video))
    try:
        cursor = -1
        for index in indices:
            index = int(index)
            if index <= cursor:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                cursor = index
            else:
                ok = True
                while cursor < index:
                    ok = cap.grab()
                    cursor += 1
                    if not ok:
                        break
                ok, frame = cap.retrieve() if ok else (False, None)
            if not ok:
                # Decode the same source-frame ordinal with FFmpeg.
                cmd = [FFMPEG, '-v', 'error', '-nostdin', '-threads', '1', '-i', str(video),
                       '-vf', f'select=eq(n\\,{index})', '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-']
                raw = subprocess.run(cmd, capture_output=True, check=True).stdout
                if not raw:
                    raise ValueError(f'Cannot decode frame {index}')
                import io
                yield Image.open(io.BytesIO(raw)).convert('RGB')
            else:
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
