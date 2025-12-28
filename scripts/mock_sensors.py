from random import random
import numpy as np

N=12

timestamp = np.arange(N)

voltage = []
for i in range(7):
    voltage.append(12 + 0.3*np.random.randn(N))
    
current = []
for i in range(7):
    current.append(1 + 0.05*np.sin(np.linspace(0,10,N))+0.02*np.random.randn(N))
    pass

print("Voltage readings:", voltage)
print("Current readings:", current)
print("Timestamps:", timestamp)