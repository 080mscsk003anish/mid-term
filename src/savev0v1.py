import numpy as np, os
os.makedirs('data', exist_ok=True)
J=np.load('data/J_regions.npy')
n=J.shape[1]
ds0=np.zeros(n)
# Example: blob around hot=40, rad=1
side=int(n**0.5); hot=40; rad=1
r0,c0=hot//side, hot%side
ds1=np.zeros(n)
for r in range(max(0,r0-rad), min(side,r0+rad+1)):
  for c in range(max(0,c0-rad), min(side,c0+rad+1)):
    ds1[r*side+c]=1.0
v0=J@ds0
v1=J@ds1
np.save('data/v0.npy', v0); np.save('data/v1.npy', v1); np.save('data/dv_real.npy', v1-v0)
print('Saved synthetic-real v0/v1 and dv_real:', (v1-v0).shape)