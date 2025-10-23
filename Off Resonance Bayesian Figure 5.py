#!/usr/bin/env python
# coding: utf-8

# In[1]:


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

from scipy.special import eval_hermite,factorial
import math
import itertools
import scipy.special as sp

#Create "Data Git" in the same directory where you save this python file.
savefolder = './Data Git/'


# In[ ]:


def steady_state(epsilon):
    H            = - Dw * ( a.dag() * a + sigma_plus * sigma_minus ) +                            g * ( a.dag() * sigma_minus + a * sigma_plus ) +                            epsilon * ( a.dag() + a )
    
    c_ops        = [np.sqrt(kappa / g) * a]
    
    rho_ss       = steadystate(H / g, c_ops, method = 'eigen')
    rho_ss_field = ptrace(rho_ss, [1])
    
    return rho_ss_field

def likelihood(epsilon):
    rho_aux    = steady_state(epsilon)
    prob_aux   = np.zeros(len(xlist))
    
    for n in range(N):
        for m in range(N):
            rhonm    = (basis(N, n).dag() * rho_aux * basis(N, m))[0, 0]
            constant = (
                np.pi ** -0.5
                * 2 ** (-(m + n) * 0.5)
                * (math.factorial(m)) ** -0.5
                * (math.factorial(n)) ** -0.5
                * np.exp(-np.power(xlist, 2))
                * np.exp( 1j * l * (m - n) )
                * rhonm
            )
            prob_aux = prob_aux + np.multiply(
                constant,
                np.multiply(sp.eval_hermite(m, xlist), sp.eval_hermite(n, xlist)),
            )
    aux_prob = np.real(np.trapz(prob_aux, xlist))

    bins = np.array(
        [np.real(prob_aux)[i : i + xwidth] for i in range(0, len(np.real(prob_aux)) - xwidth, xwidth - 1)]
    )
    xnew = np.array(
        [xlist[i : i + xwidth] for i in range(0, len(xlist) - xwidth, xwidth - 1)]
    )
    pk   = []
    for k in range(len(bins)):
        pk.append(np.trapz(bins[k], xnew[k]))

    pk_prod_aux = [pk[i] ** counting_balls[i] for i in range(bin_divisions)]
    
    return np.prod(pk_prod_aux)


# In[ ]:


N                  = 130

#l must be optimized via CFI. Current is for g/kappa = 3.
l                  = 1.7523456509973219 

#From 3 to 15
#Values optimized for Off Resonance case.

Estar_field        = [array(0.40408163), array(0.38839196), array(0.37852349),                       array(0.37026846), array(0.36597315), array(0.36560403),                       array(0.36909548), array(0.37537688), array(0.3821608),                       array(0.38708543), array(0.39253769), array(0.39610553),                       array(0.3991206), array(0.40170854), array(0.40399497)]

Dstar_field        = [array(0.15367347), array(0.11590604), array(0.0940404),                       array(0.08050505), array(0.07030303), array(0.06141414),                       array(0.05336683), array(0.046125), array(0.04011111),                       array(0.03555556), array(0.0316), array(0.0286),                       array(0.0261), array(0.024), array(0.0222)]

a                  = tensor(qeye(2),destroy(N))
sigma_minus        = tensor(sigmam(),qeye(N))
sigma_plus         = sigma_minus.dag()

A                  = destroy(N)

kappa              = 0.000001

gint               = 3

g                  = gint * kappa

eps_true           = Estar_field[gint - 3] * g
Dw                 = Dstar_field[gint - 3] * g

epsilon_vec        = np.linspace(eps_true * 0.75, eps_true * 1.25, 200)

rho_ss_field_true  = steady_state(eps_true)

accuracy           = expect( commutator(A, A.dag()), rho_ss_field_true )

xlist            = np.linspace(-9, 9, 5000)
prob             = np.zeros(len(xlist))

for n in range(N):
    for m in range(N):
        rhonm    = ( basis(N, n).dag() * rho_ss_field_true * basis(N, m) )[0,0]

        constant = np.pi**(-0.5) * 2**(-(m+n) * 0.5) *                    ( math.factorial(m) )**(-0.5) * ( math.factorial(n) )**(-0.5) *                    np.exp( - np.power(xlist, 2) ) * np.exp( 1j * l * (m - n) ) * rhonm

        prob     = prob  +                    np.multiply(constant,                    np.multiply(sp.eval_hermite(m, xlist), sp.eval_hermite(n, xlist)))


# In[ ]:


xwidth = 5
a_a    = np.real(prob)

bins   = np.array([a_a[i:i+xwidth]   for i in range(0,len(a_a)   - xwidth , xwidth - 1)])
xnew   = np.array([xlist[i:i+xwidth] for i in range(0,len(xlist) - xwidth , xwidth - 1)])

pk     = []
for k in range(len(bins)):
    pk.append( np.trapz(bins[k], xnew[k]) )

bin_divisions  = len(bins)
p_aux          = pk[0:bin_divisions]
P_god          = p_aux / sum(p_aux)

P_god[np.abs(P_god) < 1e-6] = 0

P_god          = P_god / sum(P_god)

bin_centers = np.array([np.mean(xbin) for xbin in xnew])


# In[ ]:


Measure_times      = 1000

experiment_vec     = 100

for experiment in range(experiment_vec):
    
    random_data = list(np.random.choice(bin_divisions, Measure_times, p = P_god) )
        
    split_aux  = 10
    split_data = np.array_split(random_data, split_aux)

    prior      = np.ones(len(epsilon_vec)) / len(epsilon_vec)

    for jdx in range(split_aux):
        ##---------------------------------------------------------------------------##
        ## Bayesian:
        ##---------------------------------------------------------------------------##
        counting_balls = []
        for idx in range(bin_divisions):
            counting_balls.append(list(split_data[jdx]).count(idx))

        aux_likelihood         = parfor(likelihood, epsilon_vec)

        unnormalized_posterior = aux_likelihood * prior
        posterior              = unnormalized_posterior / np.sum(unnormalized_posterior)

        prior                  = posterior

    max_likelihood = epsilon_vec[np.argmax(posterior)] / g
    
    np.save(savefolder +             "Github_Off_Estar_estimated_gint="+str(gint)+"_experiment="+str(experiment),             max_likelihood)


# In[ ]:




