"""DOVER++ technical scoring over the complete 1 FPS timeline."""
import itertools,math,random,sys
from pathlib import Path
from evaluation.common.media import frame_indices,sample_frames
PROTOCOL='dover_technical_full_timeline_1fps'
_MODELS={}

def load_model(settings,device):
    import torch,yaml
    import json
    key=(json.dumps(settings,sort_keys=True),str(device))
    if key in _MODELS:return _MODELS[key]
    sys.path.insert(0,str(settings['repo']))
    import dover.models.evaluator as evaluator
    original=evaluator.convnext_3d_tiny
    def factory(*args,**kwargs):
        kwargs['pretrained']=False
        return original(*args,**kwargs)
    evaluator.convnext_3d_tiny=factory
    try:
        options=yaml.safe_load(Path(settings['config']).read_text())
        model=evaluator.DOVER(**options['model']['args'])
    finally:
        evaluator.convnext_3d_tiny=original
    state=torch.load(settings['checkpoint'],map_location='cpu',weights_only=False)
    model.load_state_dict(state.get('state_dict',state),strict=True)
    _MODELS[key]=model.to(device).eval(),options
    return _MODELS[key]

def plan_clips(meta,block_size=32):
    indices=frame_indices(meta)
    result=[]
    for start in range(0,len(indices),block_size):
        selected=indices[start:start+block_size]
        left=selected[0]/meta['fps']
        right=(indices[start+block_size]/meta['fps']
               if start+block_size<len(indices) else meta['duration_s'])
        result.append({'source_frame_indices':selected,
            'real_frame_count':len(selected),'repeated_padding_frames':block_size-len(selected),
            'start_s':left,'end_s':right,'valid_duration_s':right-left})
    return result

def sigmoid(raw):
    z=(raw-.1107)/.07355
    return 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))

def aggregate_raw(clips):
    duration=sum(c['valid_duration_s'] for c in clips)
    if duration<=0:raise ValueError('No valid TQ clip duration')
    raw=sum(c['raw_value']*c['valid_duration_s'] for c in clips)/duration
    return raw,sigmoid(raw)

def score(video,meta,seed_path,settings,device):
    import numpy as np
    import torch
    model,opt=load_model(settings,device)
    from dover.datasets import get_spatial_fragments
    seed=sum((i+1)*b for i,b in enumerate(str(seed_path).encode()))%2**31
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    technical=opt['data']['val-l1080p']['args']['sample_types']['technical']
    plan=plan_clips(meta)
    indices=[i for clip in plan for i in clip['source_frame_indices']]
    images=iter(sample_frames(Path(video),indices,meta))
    mean=torch.tensor([123.675,116.28,103.53])[None,:,None,None]
    std=torch.tensor([58.395,57.12,57.375])[None,:,None,None]
    for clip in plan:
        selected=list(itertools.islice(images,clip['real_frame_count']))
        if len(selected)!=clip['real_frame_count']:raise ValueError('Incomplete 1 FPS TQ frame decoding')
        tensors=[torch.from_numpy(np.array(image,copy=True)).permute(2,0,1) for image in selected]
        tensors.extend([tensors[-1]]*clip['repeated_padding_frames'])
        frames=torch.stack(tensors,dim=1)
        fragments=get_spatial_fragments(frames,**technical)
        normalized=((fragments.permute(1,0,2,3)-mean)/std).permute(1,0,2,3)[None].to(device)
        with torch.inference_mode():
            raw=float(model({'technical':normalized})[0].float().mean().cpu())
        if not math.isfinite(raw):raise ValueError('Non-finite DOVER technical output')
        clip.update(raw_value=raw,value=sigmoid(raw))
        del normalized,fragments,frames,tensors,selected
    raw,value=aggregate_raw(plan)
    return {'status':'completed','value':value,'raw_value':raw,'model':'DOVER++ technical',
        'metric_protocol':PROTOCOL,'sampling_fps':1.0,'frame_count_limit':None,
        'whole_video_sampled':True,'sampled_frame_indices':indices,'real_frame_count':len(indices),
        'sampling_seed':seed,'clip_scores':plan,'covered_s':sum(c['valid_duration_s'] for c in plan),
        'frames_per_model_block':32,'only_technical_branch_evaluated':True,
        'aggregation':'valid-duration weighted technical block raw mean, then sigmoid',
        'normalization':'sigmoid((raw - 0.1107) / 0.07355)',
        'normalization_status':'Legacy display transform retained; not recalibrated for the new 1 FPS protocol',
        'units':'project 1 FPS technical diagnostic in [0,1]; higher is better',
        'comparable_to_legacy_sampling':False,'source_video_read':False,
        'checkpoint_sha256':settings.get('checkpoint_sha256')}
