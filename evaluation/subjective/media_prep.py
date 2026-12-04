"""Full-timeline MP4 copies for the judge's inline-media size limit."""
from pathlib import Path
import fcntl
import os
import subprocess
from evaluation.common.io import file_digest, read, write
from evaluation.common.media import FFMPEG, probe


def prepare(path, output, max_bytes):
    path, output = Path(path), Path(output)
    if max_bytes <= 0:
        raise ValueError('The upload limit must be positive')
    original = probe(path)
    if path.suffix.lower() == '.mp4' and original['bytes'] <= max_bytes:
        return path, dict(compressed=False, original=original)
    key = file_digest(path) + '-' + str(max_bytes)
    dest = output / (key + '.mp4')
    note = dest.with_suffix('.json')
    output.mkdir(parents=True, exist_ok=True)
    with (output / (key + '.lock')).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if dest.exists() and note.exists():
            return dest, read(note)
        return encode(path, original, output, dest, note, key, max_bytes)


def encode(path, original, output, dest, note, key, max_bytes):
    audio_bitrate = 128000 if original['has_audio'] else 0
    video_bitrate = int(max_bytes * 8 * .90 / original['duration_s']) - audio_bitrate
    if video_bitrate <= 1000:
        raise ValueError('Video is too long for the configured inline upload limit')
    common = [FFMPEG, '-v', 'error', '-nostdin', '-y', '-i', str(path), '-map', '0:v:0',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'fast',
        '-b:v', str(video_bitrate), '-pix_fmt', 'yuv420p', '-threads', '2']
    passlog = str(output / (key + '-pass'))
    temporary = dest.with_suffix('.incomplete.mp4')
    try:
        subprocess.run(common + ['-pass', '1', '-passlogfile', passlog, '-an', '-f', 'null', '-'],
                       capture_output=True, check=True)
        subprocess.run(common + ['-pass', '2', '-passlogfile', passlog, '-map', '0:a:0?',
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(temporary)], capture_output=True, check=True)
        actual = probe(temporary)
        if actual['bytes'] > max_bytes:
            raise ValueError('Prepared video still exceeds the upload size limit')
        if abs(actual['duration_s'] - original['duration_s']) > max(.10, 1 / original['fps']):
            raise ValueError('Upload preparation changed the video duration')
        if actual['has_audio'] != original['has_audio'] or abs(actual['fps'] - original['fps']) > .01:
            raise ValueError('Upload preparation changed audio availability or frame rate')
        details = dict(compressed=True, original=original, upload=actual,
                       padding_pixels=[actual['width'] - original['width'], actual['height'] - original['height']])
        os.replace(temporary, dest)
        write(note, details)
    finally:
        temporary.unlink(missing_ok=True)
        for p in output.glob(key + '-pass*'):
            p.unlink()
    return dest, details
