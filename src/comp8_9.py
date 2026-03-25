import numpy as np, matplotlib.pyplot as plt, os
os.makedirs('figures', exist_ok=True)

# load 9 best recon
x9 = np.load('data/9_anomaly_sweep/x_lam_5.337e-04.npy')

# make truth (hot=200)
n = x9.size; side = int(n**0.5)
hot = 200
truth = np.zeros(n); truth[hot] = 1.0

# load 8-style recon at lambda=0.774 (recompute quickly)
J = np.load('data/J_regions.npy')
m = J.shape[0]
# build same anomaly dv (noise=0.01, seed=0) like your script
dv_clean = J @ truth
rng = np.random.default_rng(0)
z = rng.standard_normal(m); z = z/(np.linalg.norm(z)+1e-12)
dv = dv_clean + 0.01*np.linalg.norm(dv_clean)*z

# tikhonov solve via svd
def tikh(J,dv,lam):
    U,s,Vt = np.linalg.svd(J, full_matrices=False)
    Ut = U.T@dv
    filt = s/(s**2 + lam**2)
    return Vt.T@(filt*Ut)

x8 = tikh(J, dv, 7.743e-01)

plt.figure(figsize=(12,4))
for k,(x,t) in enumerate([(truth,'Truth (hot=200)'),
                         (x8,'Recon λ=7.743e-01'),       
                         (x9,'Recon λ=5.337e-04 (best)')], start=1): 
    plt.subplot(1,3,k)
    plt.imshow(x.reshape(side,side), aspect='equal')
    plt.title(t)
    plt.colorbar(fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig('figures/9_compare_8_vs_9.png', dpi=200)
print('Saved figures/9_compare_8_vs_9.png')