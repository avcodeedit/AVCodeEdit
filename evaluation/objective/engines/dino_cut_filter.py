from bisect import bisect_right
import math
PROTOCOL = 'dinov3_within_shot'

def filter_pairs(indices,cosines,cuts):
    if len(cosines)!=max(0,len(indices)-1):raise ValueError('Incomplete saved DINO pair scores')
    if any(b<=a for a,b in zip(indices,indices[1:])):raise ValueError('DINO frames must increase')
    if not all(math.isfinite(x) for x in cosines):raise ValueError('Non-finite DINO score')
    cuts=sorted(set(int(c) for c in cuts));valid=[];excluded=[]
    for i,(left,right,score) in enumerate(zip(indices,indices[1:],cosines)):
        next_cut=bisect_right(cuts,left)
        crossing=next_cut<len(cuts) and cuts[next_cut]<=right
        (excluded if crossing else valid).append(i)
    return {'status':'completed' if valid else 'not_applicable',
        'value':sum(cosines[i] for i in valid)/len(valid) if valid else None,
        'metric_protocol':PROTOCOL,'total_pairs':len(cosines),'valid_pairs':len(valid),
        'excluded_pairs':len(excluded),'excluded_pair_indices':excluded,
        'valid_pair_fraction':len(valid)/len(cosines) if cosines else 0.,
        'cut_boundary_rule':'left_frame < cut_frame <= right_frame',
        'reason':None if valid else 'No adjacent sampled pairs remain after hard-cut exclusion'}
