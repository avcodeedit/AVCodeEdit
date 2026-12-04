"""ImageBind normalized audio/vision cosine over full-timeline clips."""
import functools,concurrent.futures,collections,json,math,subprocess,sys
from pathlib import Path
from evaluation.common.media import FFMPEG
PROTOCOL='imagebind_audio_video_cosine'
REPOSITORY=None
CHECKPOINT=None
PROTOCOL_METADATA={'calibration':{'completed':False,'status':'raw cosine similarity'},'repository_revision':'53680b02d7e37b19b124fa37bae4b6c98c38f5be'}

def configure(settings):
    global REPOSITORY,CHECKPOINT
    repo,checkpoint=Path(settings['repo']),Path(settings['checkpoint'])
    if REPOSITORY!=repo or CHECKPOINT!=checkpoint:
        load_model.cache_clear()
    REPOSITORY=repo;CHECKPOINT=checkpoint
    PROTOCOL_METADATA['checkpoint_sha256']=settings.get('checkpoint_sha256')

def plan_clips(windows, duration_s, *, whole_timeline=False):
    """Partition declared events into nonoverlapping two-second clips."""
    events = []
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError('Invalid rendered video duration')
    for index, window in enumerate(windows):
        start, end = float(window['start_s']), float(window['end_s'])
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration_s):
            raise ValueError('ImageBind event exceeds rendered output timeline')
        if not whole_timeline and window.get('source_visible', 'yes') != 'yes':
            raise ValueError('ImageBind requires a declared visible sound source')
        clips = []
        left = start
        while left < end-1e-9:
            right = min(end, left+2.0)
            if whole_timeline:
                # One real visual sample per second of valid clip content.
                # A short tail may have only one real sample; the two-frame
                # vision stem then repeats that sample as explicit padding.
                real_times=[left+min(1.0,right-left)/2]
                if right-left>1.0:
                    real_times.append(left+1.0+(right-left-1.0)/2)
                frame_times=real_times+[real_times[-1]]*(2-len(real_times))
            else:
                frame_times=[left+(right-left)*fraction for fraction in (.25,.75)]
                real_times=frame_times
            clips.append({'start_s':left,'end_s':right,
                          'frame_times_s':frame_times,
                          'real_frame_times_s':real_times,
                          'repeated_padding_frames':len(frame_times)-len(real_times),
                          'audio_padding_s':max(0.0,2.0-(right-left))})
            left = right
        events.append({'event_id':str(window.get('event_id') or f'E{index+1:03}'),
                       'start_s':start,'end_s':end,'source_visible':'not_verified' if whole_timeline else 'yes','clips':clips})
    return events

@functools.lru_cache(maxsize=1)
def load_model(device):
    import torch
    sys.path.insert(0,str(REPOSITORY))
    from imagebind.models.imagebind_model import imagebind_huge
    checkpoint = CHECKPOINT
    if not checkpoint.is_file():
        raise FileNotFoundError('Official ImageBind-Huge checkpoint is not installed')
    with torch.device('meta'):
        model = imagebind_huge(pretrained=False)
    state = torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
    model.load_state_dict(state,strict=True,assign=True)
    # Independent unused modality towers do not contribute to A/V embeddings.
    for group in ('modality_preprocessors','modality_trunks','modality_heads','modality_postprocessors'):
        modules = getattr(model,group)
        for name in list(modules.keys()):
            if name not in ('vision','audio'):
                del modules[name]
    return model.to(device=device,dtype=torch.float32).eval()

def _frame(video, seconds, notes=None):
    import torch
    # System FFmpeg supports the codecs of the actual rendered originals.
    command = [FFMPEG,'-v','error','-nostdin','-threads','1',
               '-ss',str(seconds),'-i',str(video),'-map','0:v:0','-frames:v','1',
               '-vf','scale=224:224:force_original_aspect_ratio=increase:flags=bicubic,crop=224:224',
               '-filter_threads','1','-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1']
    raw = subprocess.run(command,capture_output=True,check=True,timeout=60).stdout
    if not raw:
        # At a fractional final-frame duration, -ss may pass the final actual
        # frame PTS even though the frame is still displayed. Decode the real
        # last frame rather than inventing pixels or rejecting the full event.
        fallback=[FFMPEG,'-v','error','-nostdin','-threads','1','-sseof','-1',
            '-i',str(video),'-map','0:v:0','-vf',
            'scale=224:224:force_original_aspect_ratio=increase:flags=bicubic,crop=224:224,reverse',
            '-filter_threads','1','-frames:v','1','-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1']
        raw=subprocess.run(fallback,capture_output=True,check=True,timeout=60).stdout
        if notes is not None:notes.append({'requested_s':seconds,'fallback':'last actual displayed frame at end of stream'})
    if not raw:
        # Some containers/audio tracks extend beyond the actual visual stream.
        # -sseof is container-relative and can also land after its final frame.
        # Scale before reversing to bound memory; return the true final frame.
        fallback=[FFMPEG,'-v','error','-nostdin','-threads','1','-i',str(video),
            '-map','0:v:0','-vf',
            'scale=224:224:force_original_aspect_ratio=increase:flags=bicubic,crop=224:224,reverse',
            '-filter_threads','1','-frames:v','1','-pix_fmt','rgb24','-threads','1','-f','rawvideo','pipe:1']
        raw=subprocess.run(fallback,capture_output=True,check=True,timeout=180).stdout
        if notes is not None:notes.append({'requested_s':seconds,'fallback':'last actual visual frame; container tail exceeds video stream'})
    if len(raw) != 224*224*3:
        raise ValueError('Cannot decode ImageBind event frame')
    image = torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(224,224,3).permute(2,0,1).float()/255
    mean = image.new_tensor([.48145466,.4578275,.40821073])[:,None,None]
    std = image.new_tensor([.26862954,.26130258,.27577711])[:,None,None]
    return (image-mean)/std

def _audio(video, clip):
    import torch
    import torchaudio
    raw = subprocess.run([FFMPEG,'-v','error','-nostdin','-threads','1',
            '-ss',str(clip['start_s']),'-i',str(video),'-t',str(clip['end_s']-clip['start_s']),
            '-map','0:a:0','-ac','1','-ar','16000','-f','f32le','pipe:1'],
            capture_output=True,check=True,timeout=60).stdout
    if not raw or len(raw)%4:
        raise ValueError('Cannot decode ImageBind event audio')
    wave = torch.frombuffer(bytearray(raw),dtype=torch.float32).clone()[:32000]
    if not torch.isfinite(wave).all():
        raise ValueError('Non-finite audio samples')
    rms = float(wave.square().mean().sqrt())
    if rms <= 1e-7:
        return None, rms
    wave = torch.nn.functional.pad(wave,(0,max(0,32000-wave.numel()))).unsqueeze(0)
    wave -= wave.mean()
    mel = torchaudio.compliance.kaldi.fbank(wave,htk_compat=True,sample_frequency=16000,
        use_energy=False,window_type='hanning',num_mel_bins=128,dither=0.0,frame_length=25,frame_shift=10).T
    mel = torch.nn.functional.pad(mel,(0,max(0,204-mel.shape[1])))[:,:204]
    return ((mel+4.268)/9.138).unsqueeze(0), rms

def score_alignment(video, windows, duration_s, device, *, whole_timeline=False):
    import torch
    from torch.nn import functional as F
    protocol = PROTOCOL_METADATA
    events = plan_clips(windows,duration_s,whole_timeline=whole_timeline)
    common = {'model':'ImageBind-Huge','metric_protocol':'imagebind_huge_full_timeline_cosine_v1' if whole_timeline else PROTOCOL,
              'protocol_calibrated':protocol['calibration']['completed'],
              'protocol_status':protocol['calibration']['status'],
              'source_video_read':False,'whole_video_score':whole_timeline,
              'units':'raw audio-vision cosine [-1,1]; higher is better',
              'n_applicable_events':len(events),'aggregation':'equal-event mean; within event valid-duration-weighted clip mean',
              'window_s':2.0,'repository_revision':protocol['repository_revision'],
              'visual_sample_fps':1.0 if whole_timeline else None,
              'frame_count_limit':None,
              'inference_batch_size':8,'preprocessing_workers':4,
              'checkpoint_sha256':protocol.get('checkpoint_sha256'),
              'note':('Full output timeline, fixed two-second clips; visible sound sources are not manually verified. Semantic association, not temporal synchronization or IF/FP.' if whole_timeline else 'Declared visible sound-source events only. Semantic association, not temporal synchronization or IF/FP.')}
    scores, outcomes = [], []
    def prepare_clip(clip):
        audio,rms=_audio(video,clip)
        row={**clip,'audio_rms':rms}
        if audio is None:return row,None,None
        frame_notes=[]
        frames=torch.stack([_frame(video,t,frame_notes) for t in clip['frame_times_s']],dim=1)
        return {**row,'frame_decode_notes':frame_notes},audio,frames
    for event in events:
        values, weights, clip_scores = [], [], []
        try:
            clips=iter(event.pop('clips'))
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                pending=collections.deque()
                for _ in range(16):
                    clip=next(clips,None)
                    if clip is None:break
                    pending.append(executor.submit(prepare_clip,clip))
                while pending:
                    prepared=[pending.popleft().result() for _ in range(min(8,len(pending)))]
                    for _ in range(len(prepared)):
                        clip=next(clips,None)
                        if clip is not None:pending.append(executor.submit(prepare_clip,clip))
                    measurable=[(row,audio,frames) for row,audio,frames in prepared if audio is not None]
                    batch_values=[]
                    if measurable:
                        model=load_model(str(device))
                        visual=torch.stack([frames for row,audio,frames in measurable])[:,None].to(device)
                        sound=torch.stack([audio for row,audio,frames in measurable]).to(device)
                        with torch.inference_mode():
                            embedding=model({'vision':visual,'audio':sound})
                            batch_values=F.cosine_similarity(embedding['vision'].float(),embedding['audio'].float(),dim=-1).cpu().tolist()
                    iterator=iter(batch_values)
                    for row,audio,frames in prepared:
                        if audio is None:
                            clip_scores.append({**row,'status':'not_applicable','reason':'Numerically silent event audio','value':None})
                            continue
                        value=float(next(iterator))
                        if not math.isfinite(value) or abs(value)>1.00001:raise ValueError('Invalid cosine similarity')
                        values.append(value);weights.append(row['end_s']-row['start_s'])
                        clip_scores.append({**row,'status':'completed','value':value})
            value = sum(v*w for v,w in zip(values,weights))/sum(weights) if values else None
            outcomes.append({**event,'status':'completed' if values else 'not_applicable',
                             'value':value,'window_scores':clip_scores,
                             'measured_duration_s':sum(weights)})
            if value is not None:
                scores.append(value)
        except Exception as error:
            outcomes.append({**event,'status':'error','value':None,'error':str(error)[:1000],
                             'window_scores':clip_scores})
    measured = len(scores); failed = sum(e['status']=='error' for e in outcomes)
    return {**common,'status':'completed' if measured else 'error' if failed else 'not_applicable',
            'value':sum(scores)/measured if measured else None,'event_scores':outcomes,
            'n_measurable_events':measured,'n_failed_events':failed,
            'n_unmeasurable_events':len(events)-measured-failed,
            'coverage_status':'complete' if measured==len(events) else 'partial' if measured else 'none',
            'reason':None if measured else 'No measurable declared audiovisual events'}
