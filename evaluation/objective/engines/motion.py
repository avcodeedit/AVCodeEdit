"""AMT-S interpolation metric at 12 FPS with hard-cut exclusion."""
import math
from pathlib import Path
import sys,time
import cv2
import numpy as np
import torch,yaml
from scenedetect import open_video,SceneManager
from scenedetect.common import FrameTimecode
from scenedetect.detectors import ContentDetector
TARGET_FPS=12.0
SHORT_SIDE=512
CUT_THRESHOLD=27.0
CUT_MIN_SCENE_LEN=15
BATCH_SIZE=8
CONFIG=None
CHECKPOINT=None

def configure(settings):
    global CONFIG,CHECKPOINT,build_from_cfg,InputPadder,img2tensor,tensor2img
    repo=Path(settings['repo'])
    sys.path.insert(0,str(repo));sys.path.insert(0,str(repo/'vbench/third_party/amt'))
    from vbench.third_party.amt.utils.build_utils import build_from_cfg
    from vbench.third_party.amt.utils.utils import InputPadder,img2tensor,tensor2img
    CONFIG=Path(settings['config']);CHECKPOINT=Path(settings['checkpoint'])

def load_model(device):
    if not CONFIG.is_file(): raise FileNotFoundError(CONFIG)
    if not CHECKPOINT.is_file(): raise FileNotFoundError(CHECKPOINT)
    network_cfg=yaml.safe_load(CONFIG.read_text())['network']
    model=build_from_cfg(network_cfg)
    checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval()

def detect_hard_cuts(path:Path):
    started=time.time()
    video=open_video(str(path))
    manager=SceneManager()
    manager.add_detector(ContentDetector(threshold=CUT_THRESHOLD,min_scene_len=CUT_MIN_SCENE_LEN))
    manager.detect_scenes(video,show_progress=False)
    scenes=manager.get_scene_list()
    return sorted({int(start.frame_num) for start,_ in scenes[1:]}),time.time()-started

def vbench_scale(height:int,width:int,device:torch.device)->float:
    if device.type!='cuda': return 1.0
    vram=float(torch.cuda.get_device_properties(device).total_memory)
    anchor_resolution=1024*512
    anchor_memory=1500*1024**2
    anchor_memory_bias=2500*1024**2
    scale=anchor_resolution/(height*width)*math.sqrt(max(vram-anchor_memory_bias,1)/anchor_memory)
    scale=min(1.0,scale)
    denom=math.floor(1.0/math.sqrt(scale)*16)
    return 16.0/max(denom,1)

def is_cut_crossing(left_source_frame:int,right_source_frame:int,cut_frames:list[int])->bool:
    # A cut at the left endpoint starts a new shot and is safe; any cut after
    # that endpoint and through the right endpoint makes this interpolation
    # target straddle the shot boundary.
    return any(left_source_frame < cut <= right_source_frame for cut in cut_frames)

def score_video(model, path:Path, device:torch.device, batch_size:int=BATCH_SIZE,
                target_fps:float=TARGET_FPS, short_side:int=SHORT_SIDE):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise OSError(f'cannot open video: {path}')
    source_fps=float(cap.get(cv2.CAP_PROP_FPS)); source_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_width,source_height=width,height
    if not math.isfinite(source_fps) or source_fps<=0 or source_count<3:
        cap.release(); raise ValueError(f'invalid video metadata fps={source_fps}, frames={source_count}')
    target_fps=source_fps if target_fps<=0 else target_fps
    if source_fps < target_fps-1e-3:
        cap.release(); raise ValueError(f'source FPS {source_fps:g} is below requested {target_fps:g} FPS; avoid manufacturing duplicate frames')
    if short_side>0 and min(width,height)>short_side:
        resize_ratio=short_side/min(width,height)
        width=max(1,round(width*resize_ratio)); height=max(1,round(height*resize_ratio))

    target_count=int(math.floor((source_count-1)*target_fps/source_fps))+1
    # Use the nearest decoded source frames at the requested 12-FPS cadence.
    source_to_targets={}
    for target_idx in range(target_count):
        source_idx=int(round(target_idx*source_fps/target_fps))
        if source_idx>=source_count: continue
        source_to_targets.setdefault(source_idx,[]).append(target_idx)
    cut_frames,cut_detection_seconds=detect_hard_cuts(path)
    scale=vbench_scale(height,width,device)
    padding=max(1,int(16/scale))
    padder=InputPadder((1,3,height,width),padding)
    embt=torch.tensor(0.5,dtype=torch.float32,device=device).view(1,1,1,1)

    candidate_count=len(range(1,target_count-1,2))
    valid_scores=[]; valid_timestamps=[]; cut_timestamps=[]; pending=[]
    inference_started=time.time()

    def flush_pending():
        if not pending: return
        # Transfer compact uint8 frames once. RGB conversion, normalization,
        # padding, uint8 output quantization and MAE reduction run on the GPU.
        packed=np.stack([[item[0],item[2],item[1]] for item in pending])
        frames=torch.from_numpy(packed).to(device).permute(0,1,4,2,3)
        frames=frames[:,:,[2,1,0],:,:]  # OpenCV BGR -> model RGB, including targets.
        in0=padder.pad(frames[:,0].float().div_(255.0))
        in1=padder.pad(frames[:,1].float().div_(255.0))
        embt_batch=embt.expand(len(pending),-1,-1,-1)
        with torch.inference_mode():
            pred=padder.unpad(model(in0,in1,embt_batch,scale_factor=scale,eval=True)['imgt_pred'])
            # Match official tensor2img: multiply by 255, clip, then truncate
            # to uint8. Integer sums reproduce NumPy's MAE without copying
            # full-resolution predicted frames back to the CPU.
            predicted_u8=pred.mul(255.0).clamp_(0,255).to(torch.uint8)
            sums=(predicted_u8.to(torch.int16)-frames[:,2].to(torch.int16)).abs().sum(dim=(1,2,3),dtype=torch.int64)
            maes=(sums.double()/(height*width*3)).cpu().tolist()
        for item,mae in zip(pending,maes):
            if not math.isfinite(mae): raise ValueError('non-finite AMT interpolation MAE')
            valid_scores.append(mae); valid_timestamps.append(item[3])
        pending.clear()
    last_even=None; middle=None; target_idx_now=-1; source_idx_now=-1
    try:
        source_idx=0
        while source_idx < source_count and source_idx <= max(source_to_targets):
            if not cap.grab(): break
            targets=source_to_targets.get(source_idx)
            if targets:
                ok,bgr=cap.retrieve()
                if not ok: raise OSError(f'failed to decode selected source frame {source_idx}')
                if (height,width)!=(source_height,source_width):
                    bgr=cv2.resize(bgr,(width,height),interpolation=cv2.INTER_AREA)
                # source_fps >= target_fps gives distinct sampled indices.
                for target_idx in targets:
                    if target_idx%2==0:
                        if last_even is not None and middle is not None:
                            left_idx,left_target,left_rgb=last_even
                            mid_idx,mid_target,mid_rgb=middle
                            if is_cut_crossing(left_idx,source_idx,cut_frames):
                                cut_timestamps.append(mid_target/target_fps)
                            else:
                                pending.append((left_rgb,mid_rgb,bgr,mid_target/target_fps))
                                if len(pending)>=batch_size: flush_pending()
                        last_even=(source_idx,target_idx,bgr); middle=None
                    else:
                        middle=(source_idx,target_idx,bgr)
            source_idx+=1
    finally:
        cap.release()
    flush_pending()
    inference_seconds=time.time()-inference_started
    if len(valid_scores)==0: raise ValueError(f'no valid interpolation targets after hard-cut exclusion ({candidate_count} candidates)')
    mean_mae=float(np.mean(valid_scores))
    score=float(1.0-mean_mae/255.0)
    if not math.isfinite(score): raise ValueError('non-finite Motion Smoothness score')
    return {
        'source_fps':source_fps,'target_fps':target_fps,'source_frame_count':source_count,
        'source_width':source_width,'source_height':source_height,'resize_short_side_limit':short_side,
        'resampled_frame_count':target_count,'width':width,'height':height,'amt_scale_factor':scale,
        'scene_detector':'PySceneDetect ContentDetector','scene_cut_threshold':CUT_THRESHOLD,
        'scene_cut_min_scene_len_source_frames':CUT_MIN_SCENE_LEN,'detected_hard_cut_count':len(cut_frames),
        'cut_detection_elapsed_seconds':round(cut_detection_seconds,3),
        'interpolation_elapsed_seconds':round(inference_seconds,3),
        'detected_hard_cut_source_frame_indices':cut_frames,
        'candidate_interpolated_frame_count':candidate_count,
        'hard_cut_excluded_frame_count':len(cut_timestamps),
        'hard_cut_excluded_timestamps_s':cut_timestamps,
        'valid_interpolated_frame_count':len(valid_scores),
        'effective_frame_coverage':float(len(valid_scores)/candidate_count) if candidate_count else 0.0,
        'mean_mae_0_255':mean_mae,'motion_smoothness':score,
        'frame_level_mae':[
            {'timestamp_s':float(t),'mae_0_255':float(v),'smoothness':float(1.0-v/255.0)}
            for t,v in zip(valid_timestamps,valid_scores)
        ],
    }
