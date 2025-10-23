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


N              = 700

method_aux     = 'eigen'

a              = tensor( qeye(2) , destroy(N) )
sx             = tensor( sigmax(),    qeye(N) )
sy             = tensor( sigmay(),    qeye(N) )
sz             = tensor( sigmaz(),    qeye(N) )
sp             = tensor( sigmap(),    qeye(N) )
sm             = tensor( sigmam(),    qeye(N) )

kappa          = 0.000001

gint           = 5 #Variable, in main text is taken from 3 to 25.

g              = gint * kappa

#The value of DeltaC needs to be optimized (see main text) for a given gint.
DeltaC         = 0.0944 * g ##!!

E_vec          = np.linspace(0.3 * g, 0.5 * g, 200)

div            = 5
E_parts        = np.array_split(E_vec, div)
    
Off_Max_QFI_total_vec_parts = []
Off_Max_QFI_field_vec_parts = []
Off_Max_QFI_qubit_vec_parts = []

for idx in range(div):
        
    aux = parfor(main, E_parts[idx])
    
    Off_Max_QFI_total_vec_parts.append(aux[0])
    Off_Max_QFI_qubit_vec_parts.append(aux[1])
    Off_Max_QFI_field_vec_parts.append(aux[2])

Off_Max_QFI_total_vec  = np.concatenate(Off_Max_QFI_total_vec_parts)
Off_Max_QFI_field_vec  = np.concatenate(Off_Max_QFI_field_vec_parts)
Off_Max_QFI_qubit_vec  = np.concatenate(Off_Max_QFI_qubit_vec_parts)

results = {
        "Max_QFI_total":      max(Off_Max_QFI_total_vec),
        "Estar_total":        E_vec[np.argmax(Off_Max_QFI_total_vec)],
        "Max_QFI_field":      max(Off_Max_QFI_field_vec),
        "Estar_field":        E_vec[np.argmax(Off_Max_QFI_field_vec)],
        "Max_QFI_qubit":      max(Off_Max_QFI_qubit_vec),
        "Estar_qubit":        E_vec[np.argmax(Off_Max_QFI_qubit_vec)],}

filename  = f"Github_OnResonant_Scaling_gint={gint}.npz"
full_path = os.path.join(savefolder, filename)

np.savez(full_path, **results)

fig, ax = plt.subplots(1, 3, figsize=(16, 4))

ax[0].plot(E_vec / g, Off_Max_QFI_total_vec)
ax[0].axvline(E_vec[np.argmax(Off_Max_QFI_total_vec)] / g,               color='k', linestyle='--', label='max')
ax[0].set_xlabel(r"$E/g$")
ax[0].set_ylabel(r"$g^2 Q_\mathrm{total}$")
ax[0].legend()

ax[1].plot(E_vec / g, Off_Max_QFI_field_vec)
ax[1].axvline(E_vec[np.argmax(Off_Max_QFI_field_vec)] / g,               color='k', linestyle='--', label='max')
ax[1].set_xlabel(r"$E/g$")
ax[1].set_ylabel(r"$g^2 Q_\mathrm{field}$")
ax[1].legend()

ax[2].plot(E_vec / g, Off_Max_QFI_qubit_vec)
ax[2].axvline(E_vec[np.argmax(Off_Max_QFI_qubit_vec)] / g,               color='k', linestyle='--', label='max')
ax[2].set_xlabel(r"$E/g$")
ax[2].set_ylabel(r"$g^2 Q_\mathrm{qubit}$")
ax[2].legend()

plt.tight_layout()

plt.title(r"$\Delta/g$" + " must be optimized!")

plt.show()

print("Off resonance case: Delta/g must be optimized for a given g/kappa.")
print("~~~Data to save for g/kappa = ", gint)

print("To save this E/g for the whole state: ", E_vec[np.argmax(Off_Max_QFI_total_vec)] / g)
print("To save this E/g for the qubit state: ", E_vec[np.argmax(Off_Max_QFI_qubit_vec)] / g)
print("To save this E/g for the field state: ", E_vec[np.argmax(Off_Max_QFI_field_vec)] / g)


# In[ ]:




