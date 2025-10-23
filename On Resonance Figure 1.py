#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
os.environ["OMP_NUM_THREADS"] = "1"

from qutip import *
from pylab import *
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.labelsize']  = 18
plt.rcParams['axes.titlesize']  = 16
plt.rcParams['xtick.labelsize'] = 16
plt.rcParams['ytick.labelsize'] = 16
plt.rcParams['legend.fontsize'] = 16

#Create "Data Git" in the same directory where you save this python file.
savefolder = './Data Git/'


# In[ ]:


def main(E):
    
    d_E       = E / 1e+6
    
    DeltaC    = 0.0

    DeltaQ    = DeltaC

    H         = - DeltaC * a.dag() * a - DeltaQ * sp * sm                 + g * (sp * a + sm * a.dag())                 + E * (a.dag() + a)

    Hp        = - DeltaC * a.dag() * a - DeltaQ * sp * sm                 + g * (sp * a + sm * a.dag())                 + (E + d_E) * (a.dag() + a)

    Hm        = - DeltaC * a.dag() * a - DeltaQ * sp * sm                 + g * (sp * a + sm * a.dag())                 + (E - d_E) * (a.dag() + a)

    H2p       = - DeltaC * a.dag() * a - DeltaQ * sp * sm                 + g * (sp * a + sm * a.dag())                 + (E + 2 * d_E) * (a.dag() + a)

    H2m       = - DeltaC * a.dag() * a - DeltaQ * sp * sm                 + g * (sp * a + sm * a.dag())                 + (E - 2 * d_E) * (a.dag() + a)

    cops      = [np.sqrt(kappa / g) * a]

    rssp      = steadystate(Hp  / g, cops, method = method_aux)   
    rssm      = steadystate(Hm  / g, cops, method = method_aux)
    rss2p     = steadystate(H2p / g, cops, method = method_aux)
    rss2m     = steadystate(H2m / g, cops, method = method_aux)
    rss       = steadystate(H   / g, cops, method = method_aux)
    
    ###################################################################### WHOLE
    diff      = (-rss2p + 8*rssp - 8*rssm + rss2m) / (12 * d_E)

    tol       = 1e-8
    val, vec  = rss.eigenstates()
    QFI_total = 0

    for i in range(len(val)):
        for j in range(len(val)):
            if (val[i] + val[j]) > tol:
                num       = np.abs( (vec[i].dag() * diff * vec[j])[0,0] )**2
                den       = (val[i] + val[j])
                QFI_total = QFI_total + 2 * (num / den)

            else:
                True  

    Sx        = expect(sx, rss)
    Sy        = expect(sy, rss)
    Sz        = expect(sz, rss)

    acc       = expect( commutator(a, a.dag()), rss )
    nss       = np.real(expect( a.dag() * a, rss ))

    ###################################################################### QUBIT

    rsspqubit  = ptrace(rssp , [0])
    rssmqubit  = ptrace(rssm , [0])
    rss2pqubit = ptrace(rss2p, [0])
    rss2mqubit = ptrace(rss2m, [0])
    rssqubit   = ptrace(rss  , [0])

    diffqubit  = (-rss2pqubit + 8*rsspqubit - 8*rssmqubit + rss2mqubit) / (12 * d_E)

    val, vec   = rssqubit.eigenstates()
    QFI_qubit  = 0

    for i in range(len(val)):
        for j in range(len(val)):
            num       = np.abs( (vec[i].dag() * diffqubit * vec[j])[0,0] )**2
            den       = (val[i] + val[j])
            QFI_qubit = QFI_qubit + 2 * (num / den)

            
    ###################################################################### FIELD

    rsspfield  = ptrace(rssp , [1])
    rssmfield  = ptrace(rssm , [1])
    rss2pfield = ptrace(rss2p, [1])
    rss2mfield = ptrace(rss2m, [1])
    rssfield   = ptrace(rss  , [1])

    difffield  = (-rss2pfield + 8*rsspfield - 8*rssmfield + rss2mfield) / (12 * d_E)

    val, vec   = rssfield.eigenstates()
    QFI_field  = 0

    for i in range(len(val)):
        for j in range(len(val)):
            if (val[i] + val[j]) > tol:
                num       = np.abs( (vec[i].dag() * difffield * vec[j])[0,0] )**2
                den       = (val[i] + val[j])
                QFI_field = QFI_field + 2 * (num / den)
            else:
                True

    return np.real(QFI_total) * g**2,            np.real(QFI_qubit) * g**2,            np.real(QFI_field) * g**2,            np.real(acc),            np.real(nss),            np.real(Sx),            np.real(Sy),            np.real(Sz)


# In[ ]:


#N must be chosen to ensure that the desired level of accuracy is maintained.
N          = 500

method_aux = 'eigen'

a          = tensor( qeye(2) , destroy(N) )
sx         = tensor( sigmax(),    qeye(N) )
sy         = tensor( sigmay(),    qeye(N) )
sz         = tensor( sigmaz(),    qeye(N) )
sp         = tensor( sigmap(),    qeye(N) )
sm         = tensor( sigmam(),    qeye(N) )

kappa      = 0.000001

#Any value of gint_vec can be used here without restriction.
gint_vec   = [2 * np.sqrt(6), 2 * np.sqrt(25), 2 * np.sqrt(56)]


# In[ ]:


for gint in gint_vec:
        
    g = gint * kappa

    E_sets = [
        ("aux1", np.round(np.linspace(0.3 , 0.5 , 50) * g, 8)),
        ("aux2", np.round(np.linspace(0.5 , 0.55, 50) * g, 8)),
        ("aux3", np.round(np.linspace(0.55, 0.6 , 50) * g, 8)),
        ("aux4", np.round(np.linspace(0.6 , 0.8 , 50) * g, 8)),
    ]

    for aux_label, E_vec in E_sets:
        aux_results = parfor(main, E_vec)

        results = {
            "E_vec":      E_vec,
            "QFI_total":  aux_results[0],
            "QFI_qubit":  aux_results[1],
            "QFI_field":  aux_results[2],
            "acc":        aux_results[3],
            "nss":        aux_results[4],
            "Sx":         aux_results[5],
            "Sy":         aux_results[6],
            "Sz":         aux_results[7],
        }

        filename  = f"Github_Resonant_{aux_label}_gint={gint}.npz"
        full_path = os.path.join(savefolder, filename)
        np.savez(full_path, **results)


# In[ ]:


N           = 500

gint_aux    = 2 * np.sqrt(56)

g           = gint_aux * kappa

Eint_vec    = [0.4, 0.5, 0.6]

state_qubit = []
state_field = []

for Eint in Eint_vec:
    
    E         = Eint * g

    d_E       = E / 1e+6
    DeltaC    = 0.0
    DeltaQ    = DeltaC

    H         = - DeltaC * a.dag() * a - DeltaQ * sp * sm                 + g * (sp * a + sm * a.dag())                 + E * (a.dag() + a)

    cops      = [np.sqrt(kappa / g) * a]

    rss       = steadystate(H / g, cops, method = method_aux)

    acc       = expect( commutator(a, a.dag()), rss )

    state_qubit.append( ptrace(rss  , [0]) )
    state_field.append( ptrace(rss  , [1]) )


# In[ ]:


cmapaux   = 'plasma'

scale     = 0.7
fs_aux    = 16
fs_legend = 16
fig, axs  = plt.subplots(3, 3, figsize=(14 * scale, 14 * scale)) # x y

lw_aux      = 2.5
line_styles = ['-', '--', '-.']

plot_info_qfi = [
    ("Total QFI", "QFI_total"),
    ("Field QFI", "QFI_field"),
    ("Qubit QFI", "QFI_qubit")
]

plot_info_spin = [
    ("Sx title", "Sx"),
    ("Sy title", "Sy"),
    ("Sz title", "Sz")
]

def load_data(gint, kappa, key, savefolder):
    g = gint * kappa

    x_all, y_all = [], []
    for i in range(1, 5):
        filename = f"Github_Resonant_aux{i}_gint={gint}.npz"
        data = np.load(os.path.join(savefolder, filename))
        x_all.append(data['E_vec'] / g)
        y_all.append(data[key]) # * (g**2 if 'QFI' in key else 1))
    x = np.concatenate(x_all)
    y = np.concatenate(y_all)

    return x, y, g

for col, (title, key) in enumerate(plot_info_qfi):
    ax = axs[0, col]
    for idx, gint in enumerate(gint_vec):
        x, y, g = load_data(gint, kappa, key, savefolder)
        ax.plot(x, y, lw=lw_aux, label=r"$N=$"+str(np.round((gint/2)**2, 1)), linestyle=line_styles[idx])
    ax.set_xlabel(r"$\mathcal{E}/g$")
    if key == "QFI_total":
        ax.set_ylabel(r"$g^2 \mathcal{Q}_\mathrm{whole}$")
    elif key == "QFI_field":
        ax.set_ylabel(r"$g^2 \mathcal{Q}_\mathrm{field}$")
    elif key == "QFI_qubit":
        ax.set_ylabel(r"$g^2 \mathcal{Q}_\mathrm{qubit}$")
        
    ax.axvline(x=0.5, color='black', linestyle=':')
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    ax.yaxis.major.formatter._useMathText = True
    ax.grid(False)

    ax.text(0.02, 0.95, f"({chr(97+col)})", transform=ax.transAxes,
            fontsize=fs_aux, fontweight='bold', color='black', va='top', ha='left')

handles, labels = axs[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right', ncol=3, fontsize=fs_legend, frameon=False)

fig.text(0.1, 0.965, "On resonance, " + r"$\Delta=0$", fontsize=fs_legend)

xvec = np.linspace(-19, 19, 100)
yvec = np.linspace(-10, 2 , 100)

for idx in range(3):
    ax = axs[1, idx]
    W = wigner(state_field[idx], xvec, yvec)
    cont = ax.contourf(xvec, yvec, W, 100, cmap=cmapaux)
    ax.set_xlabel('x')
    ax.set_ylabel('p')
    ax.set_title(r"$\mathcal{E}=$" + str(Eint_vec[idx]) + r"$g$")
    if idx == 2:
        cbar = fig.colorbar(cont, ax=ax)
        cbar.ax.tick_params(labelleft=False, labelright=False)
        
        cbar.ax.text(1.2, 0, "0", transform=cbar.ax.transAxes,
                     ha='left', va='bottom', fontsize=fs_aux)
        cbar.ax.text(1.2, 1, ">0", transform=cbar.ax.transAxes,
                     ha='left', va='top', fontsize=fs_aux)

    ax.text(0.02, 0.95, f"({chr(100+idx)})", transform=ax.transAxes,
            fontsize=fs_aux, fontweight='bold', color='white', va='top', ha='left')
    
    ax.text(0.1, 0.5, r"$N=$"+str(np.round(np.power(np.divide(gint_aux, 2),2),1)),             transform=ax.transAxes, fontsize=fs_aux, color='white', va='top', ha='left')

for col, (title, key) in enumerate(plot_info_spin):
    ax = axs[2, col]
    for idx, gint in enumerate(gint_vec):
        x, y, g = load_data(gint, kappa, key, savefolder)
        ax.plot(x, y, lw=lw_aux, label=rf"$N={(gint/4)**2}$", linestyle=line_styles[idx])
    ax.set_xlabel(r"$\mathcal{E}/g$")
    if key == "Sx":
        ax.set_ylabel(r"$\langle \sigma_x \rangle$")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    elif key == "Sy":
        ax.set_ylabel(r"$\langle \sigma_y \rangle$")
        ax.set_ylim(-0.1, 0.1)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2))
    elif key == "Sz":
        ax.set_ylabel(r"$\langle \sigma_z \rangle$")
    ax.axvline(x=0.5, color='black', linestyle=':')
    ax.ticklabel_format(style='plain', axis='y', scilimits=(0, 0))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.yaxis.major.formatter._useMathText = True
    ax.grid(False)
    ax.set_title("")

    ax.text(0.98, 0.05, f"({chr(103+col)})", transform=ax.transAxes,
            fontsize=fs_aux, fontweight='bold', color='black', va='bottom', ha='right')

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.show()


# In[ ]:




