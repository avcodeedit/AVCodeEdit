import math

def prepare_crop(audio,sample_rate,window):
    import numpy as np
    start=max(0,round(window['start_s']*sample_rate))
    end=min(len(audio),round(window['end_s']*sample_rate))
    crop=audio[start:end]
    if not len(crop):raise ValueError('Empty detected speech crop')
    valid_duration=len(crop)/sample_rate
    if valid_duration>3+1/sample_rate:
        raise ValueError('This UTMOS protocol requires speech windows no longer than three seconds')
    target=3*sample_rate
    padded=np.tile(crop,math.ceil(target/len(crop)))[:target] if len(crop)<target else crop
    return padded,{'valid_duration_s':valid_duration,'model_input_duration_s':len(padded)/sample_rate,
        'model_padding_s':max(0.,len(padded)/sample_rate-valid_duration),
        'padding_method':'repeat valid crop to match native 3-second SSL input' if len(crop)<target else 'none'}

def duration_weighted_mean(values,durations):
    if not values or len(values)!=len(durations) or any(d<=0 for d in durations):
        raise ValueError('Missing or invalid speech durations')
    return sum(v*d for v,d in zip(values,durations))/sum(durations)
