import numpy as np

L1, L2 = 20.0, 23.0            # thigh, shank, cm
s = np.linspace(0, 1, 2001)

def ik(x, z):                  # x forward, z down from hip (cm)
    r = np.hypot(x, z)
    knee = np.pi - np.arccos((L1**2 + L2**2 - r**2)/(2*L1*L2))
    hip = np.arctan2(x, z) - np.arctan2(L2*np.sin(knee), L1 + L2*np.cos(knee))
    return np.degrees(hip), np.degrees(knee)

def bezier(P):
    t = s[:, None]
    P = np.array(P, float)
    return (1-t)**3*P[0] + 3*(1-t)**2*t*P[1] + 3*(1-t)*t**2*P[2] + t**3*P[3]

def gait(H, S, h, beta, slope=0, rough=0):
    x0 = -H*np.tan(np.radians(slope))
    e = S*(1-beta)/(3*beta)
    sw = bezier([(-S/2, 0), (-S/2-e, 4*h/3), (S/2+e, 4*h/3), (S/2, 0)])
    st = np.c_[np.linspace(S/2, -S/2, 2001), 0*s]
    return report(np.r_[sw, st], x0, H, rough)

def stairs(rise=15, tread=28, H=26, beta=0.8):
    th = np.arctan2(rise, tread)
    lam = np.hypot(rise, tread)
    S = beta*lam
    d = (1-beta)*lam
    W = [(0, 0), (-3, 20), (lam, 18), (lam, 0)]   # along / normal to stair line
    P = [(a - d*i/3 - S/2, b) for i, (a, b) in enumerate(W)]
    st = np.c_[np.linspace(S/2, -S/2, 2001), 0*s]
    return report(np.r_[bezier(P), st], -H*np.tan(th), H, 0)

def report(p, x0, H, rough):   # returns hip min, hip max, knee min, knee max
    out = [ik(p[:, 0]+x0+dx, H-p[:, 1]+dz)
           for dx in (-rough, 0, rough) for dz in (-rough, 0, rough)]
    h = np.array([o[0] for o in out])
    k = np.array([o[1] for o in out])
    return [round(float(v), 1) for v in (h.min(), h.max(), k.min(), k.max())]

print("home", ik(0, 30))
print("flat", gait(30, 14, 5, 0.5))
print("slippery", gait(30, 8, 3, 0.75))
print("rough", gait(30, 10, 8, 0.75, rough=3))
print("obstacle", gait(30, 14, 10, 0.75))
print("up20", gait(28, 12, 6, 0.75, 20))
print("down20", gait(28, 12, 6, 0.75, -20))
print("up25", gait(28, 10, 6, 0.8, 25))
print("down25", gait(28, 10, 6, 0.8, -25))
print("stairs", stairs())