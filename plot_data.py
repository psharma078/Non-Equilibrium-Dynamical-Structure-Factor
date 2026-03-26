import sys
import numpy as np
from numpy import sin,cos,log,pi,sqrt,exp
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import h5py
from joblib import Parallel, delayed
import csv

num_cores = 40

L = 16
Nup = 8
Ndn = 8
Ntot = Nup+Ndn
F = 0.2
Ω = 8.0
fname = f"data_steadyState_L{L}_Ntot{Ntot}_F{F}_Omega{Ω}.h5"

time, time_avr = 0, 0
E_t, E_avr = 0, 0
doublon_t, doublon_avr = 0, 0

with h5py.File(fname, "r") as f:
    print("Keys: %s" % list(f.keys()))
    
    # Access a dataset by keys
    time = f["time"][:]
    time_avr = f["time_avr"][:]
    E_t = f["E_t"][:]
    E_avr = f["E_avr_t"][:]
    doublon_avr = f["doublon_avr_t"][:]
    doublon_t = f["doublon_t"][:]

###############################################################
#### Plot photoinduced energy and doublon as a function of time
###############################################################
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3))
for ax in axs:
    ax.tick_params(direction='in', top=True, right=True, labelsize=12)
# Top plot (Energy)
axs[0].plot(time_avr, E_avr)
#axs[0].plot(time, E_t)
axs[0].set_xlabel("time "+ r"$(t)$", fontsize=12)
axs[0].set_ylabel(r"$\Delta E_{avr} [t_h]$",  fontsize=12)

# Bottom plot (Doublon)
axs[1].plot(time, doublon_t)
axs[1].plot(time_avr, doublon_avr, marker='o', markersize=3, linestyle="--", color='k')
axs[1].set_xlabel("time "+ r"$(t)$", fontsize=12)
axs[1].set_ylabel(r"$x_{ph}[t]$", fontsize=12)

plt.tight_layout()
plt.show()

################################################################
### read data and plot real space-time correlation
################################################################
fname = f"data_noneq_Axt_L{L}_Ntot{Ntot}_F{F}_Omega{Ω}.h5"
Ln=0
cut = 0
Axt = []
with h5py.File(fname, "r") as f:
    #print("Keys: %s" % list(f.keys()))

    time = f["time_spec"][:]
    #time = np.array([0.1*x for x in range(61)])
    ntot_st = f["Ntot0"][:]
    #plt.plot(np.arange(L)+1, ntot_st, color='k')
    for n in range(len(time)):
        ntot_t = f["Ntot"+str(n)][:]
        corr = f["correlation"+str(n)][:] - ntot_st[L//2] * ntot_t #for charge
        #if n==40: plt.plot(np.arange(L)+1, ntot_t, marker="o", color='blue', linestyle="--")
        corr = corr[cut:L-cut]
        if n==1: print(corr)
        Ln = len(corr)
        #print("total number : ",time[n], sum(corr)/ntot[Ln//2])
        Axt.append(corr)

Axt = np.array(Axt).flatten()
print("Ln :", Ln)
site = np.tile(np.arange(1,Ln+1),len(time))
site_old = np.tile(np.arange(cut, L-cut),len(time))
time = np.repeat(time,Ln)

Gxt = -1j*Axt
ReG = Gxt.real
ImG = Gxt.imag

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_trisurf(time, site_old-L//2, ImG,
                       cmap=plt.cm.jet,
                       linewidth=0,
                       antialiased=True,
                       alpha=0.8)
#ax.set_zlim(min(ImG)+0.5, max(ImG)+0.5)
ax.set_xlabel('time '+r'$(t)$',rotation=45,fontsize=12)
ax.set_ylabel('position '+r'$(x)$',fontsize=12)
ax.set_zlabel(r'$Im.G(x,t)$', rotation=180,fontsize=12)
ax.grid(False)
ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.xaxis.pane.set_edgecolor('white')
ax.yaxis.pane.set_edgecolor('white')
ax.zaxis.pane.set_edgecolor('white')
#fig.colorbar(surf, shrink=0.5, aspect=5)
ax.view_init(elev=40, azim=-155,roll=3)

########################################################
###### plot dynamical structure factor #################
########################################################
xo = Ln//2
delt=0.1
Tmax = max(time)
gaussian = exp(-4*(time/Tmax)**2)
ImG_gau = ImG*gaussian
site = site-xo

def dsf(q,omega):
    Gqw = 2*delt*np.sum(cos(omega*time)*cos(q*site)*ImG_gau)
    Sqw = -(1.0/np.pi)*Gqw
    #if Sqw <0: Sqw=0
    return Sqw

k = [np.pi/(1*Ln)*j for j in range(-Ln,Ln+1)]
#k = [2.0*np.pi/L*j for j in range(2,L-1)]
lenk = len(k)
omega = [0.05*n for n in range(241)] # change the range as you need
lenw = len(omega)
k, omega = np.meshgrid(k,omega)
q_w = np.vstack((k.flatten(),omega.flatten())).T

solver = lambda j: dsf(q_w[j][0],q_w[j][1])
dyn_str_fac = np.array(Parallel(n_jobs=num_cores)(delayed(solver)(j) for j in range(len(q_w))))
dyn_str_fac = dyn_str_fac.reshape(lenw,lenk)

import matplotlib.colors as mcolors
colors = [
    (1.0, 1.0, 1.0),      # 0.0: Pure White
    (0.45, 0.7, 1.0),      # 0.1: Very Pale Blue (the "mist" effect)
    (0.2, 0.5, 0.8),      # 0.3: Soft Medium Blue (lighter than before)
    (0.1, 0.7, 0.6),      # 0.5: Teal/Green
    (0.9, 0.8, 0.1),      # 0.8: Muted Gold
    (1.0, 0.95, 0.2)      # 1.0: Bright Yellow
]
# Create the colormap
custom_parula = mcolors.LinearSegmentedColormap.from_list('white_parula', colors)
cmap = custom_parula
fig2,ax2 = plt.subplots(figsize=(3.5,3))
plt.subplots_adjust(left=0.1,
                    bottom=0.1,
                    right=0.9,
                    top=0.9,
                    wspace=0.4,
                    hspace=0.4)
ax2.set_xlabel(r'$q_{\text{chain}}$ (r.l.u)', weight='bold',fontsize=15)
ax2.set_ylabel(r'$\omega$', fontsize=16)

c = ax2.pcolormesh(k/(2*pi),omega,dyn_str_fac,shading = 'gouraud',cmap = cmap)#, vmin=0, vmax=0.16)
cb = fig2.colorbar(c, ax=ax2, shrink=1, pad=0.01, label=r'$N(q,\omega)$ [arb. unit]')
#ax2.set_xlim(0,2.0*np.pi)
#ax2.set_xlim(0,1.0)
plt.show()
