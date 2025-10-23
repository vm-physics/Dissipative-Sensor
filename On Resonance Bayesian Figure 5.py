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


# In[2]:


def steady_state(epsilon):
    H            = - delta_w * ( a.dag() * a + sigma_plus * sigma_minus ) +                            g * ( a.dag() * sigma_minus + a * sigma_plus ) +                            epsilon * ( a.dag() + a )
    
    c_ops        = [np.sqrt(kappa / g) * a]
    
    rho_ss       = steadystate(H / g, c_ops, method = 'eigen')
    rho_ss_field = ptrace(rho_ss, [1])
    
    return rho_ss_field

def likelihood(epsilon):
    
    seed = int((time.time() * 1e6) % 2**32) + os.getpid() + epsilon
    np.random.seed(seed)
    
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


# In[3]:


N                  = 130

#From 3 to 20. Already optimized values
Estar_field        = [0.79497487,  0.71582915,  0.66984925,  0.63934673,  0.61763819,
                      0.60090452,  0.58899497,  0.57829146,  0.57115578,  0.5639196 ,
                      0.55874372,  0.55452261,  0.55100503,  0.54693467,  0.54393939,
                      0.54090909,  0.53888889,  0.53686869]

a                  = tensor(qeye(2),destroy(N))
sigma_minus        = tensor(sigmam(),qeye(N))
sigma_plus         = sigma_minus.dag()

A                  = destroy(N)

delta_w            = 0 #On Resonance Case
kappa              = 0.000001

gint               = 3 #<========== This value ranges from 3 to 9.

g                  = gint * kappa

eps_true           = Estar_field[gint - 3] * g

epsilon_vec        = np.linspace(eps_true * 0.75, eps_true * 1.25, 200)

rho_ss_field_true  = steady_state(eps_true)

accuracy           = expect( commutator(A, A.dag()), rho_ss_field_true )

xlist            = np.linspace(-9, 9, 5000)
prob             = np.zeros(len(xlist))
l                = np.pi / 2 #This is also already optimized.

for n in range(N):
    for m in range(N):
        rhonm    = ( basis(N, n).dag() * rho_ss_field_true * basis(N, m) )[0,0]

        constant = np.pi**(-0.5) * 2**(-(m+n) * 0.5) *                    ( math.factorial(m) )**(-0.5) * ( math.factorial(n) )**(-0.5) *                    np.exp( - np.power(xlist, 2) ) * np.exp( 1j * l * (m - n) ) * rhonm

        prob     = prob  +                    np.multiply(constant,                    np.multiply(sp.eval_hermite(m, xlist), sp.eval_hermite(n, xlist)))


# In[4]:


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

bin_centers    = np.array([np.mean(xbin) for xbin in xnew])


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
    
    np.save(savefolder +             "Github_Estar_estimated_gint="+str(gint)+"_experiment="+str(experiment),             max_likelihood)

