"""Canonical-Y contact targets. No landmark permutation or mesh modification."""
import numpy as np
PAIRS=((61,67),(62,66),(63,65))
def contact_targets(landmarks):
 target=np.array(landmarks,copy=True);changed=[]
 for upper,lower in PAIRS:
  gap=float(target[upper,1]-target[lower,1])
  if gap<0:
   middle=(target[upper,1]+target[lower,1])/2
   target[upper,1]=middle;target[lower,1]=middle
   changed.append({'upper':upper,'lower':lower,'original_signed_gap':gap})
 return target,changed
