
def split_speech_timestamps(timestamps,sample_rate,audio_samples,max_seconds=3):
    """Partition detected spans without overlap or dropping a short tail."""
    step=round(max_seconds*sample_rate)
    if sample_rate<=0 or step<1:raise ValueError('Invalid speech sampling configuration')
    windows=[];previous_end=0
    for span in timestamps:
        left=max(previous_end,0,int(span['start']));end=min(audio_samples,int(span['end']))
        while left<end:
            right=min(end,left+step)
            windows.append({'start_s':left/sample_rate,'end_s':right/sample_rate,
                'valid_duration_s':(right-left)/sample_rate,'chunking_policy':'nonoverlap_max3s_v2'})
            left=right
        previous_end=max(previous_end,end)
    return windows

def detect(path):
    import numpy as np
    import soundfile as sf
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    audio,sr=sf.read(path,dtype='float32')
    if sr!=16000 or audio.ndim!=1:
        raise ValueError('VAD requires mono 16kHz final-output audio')
    if not np.isfinite(audio).all():
        raise ValueError('Non-finite final-output audio')
    rms=float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    options=VadOptions(threshold=.6,min_speech_duration_ms=500,
        max_speech_duration_s=float('inf'),min_silence_duration_ms=400,speech_pad_ms=120)
    timestamps=get_speech_timestamps(audio,vad_options=options,sampling_rate=sr)
    windows=split_speech_timestamps(timestamps,sr,len(audio))
    return {'detector':'faster-whisper packaged Silero ONNX VAD',
        'policy':'silero_final_mix_v1','threshold':.6,'human_verified':False,
        'chunking_policy':'nonoverlap_max3s_v2','max_chunk_duration_s':3,
        'speech_duration_s':sum(w['valid_duration_s'] for w in windows),
        'vad_context_padding_s':.12,'detected_speech_spans':timestamps,
        'audio_rms':rms,'audio_duration_s':len(audio)/sr,'speech_windows':windows,
        'reason':None if windows else 'No speech detected in the final mix by the configured Silero VAD',
        'note':'Speech detection, not ASR transcription or proof that speech is unmasked.'}
