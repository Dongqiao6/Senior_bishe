# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 12:54:28 2019

@author: CChen
"""
##############分成两段再拼接起来
import numpy as np
import matplotlib.pyplot as plt
from dmp import MyDmp


move_pos = np.loadtxt('./move/pos.txt')
clean_pos = np.loadtxt('./clean/pos.txt')

ob_force = np.loadtxt('./clean/ob_force.txt')
filter_force = np.loadtxt('./clean/filter_force.txt')

    
time = np.linspace(0, 0.02 * len(clean_pos) - 0.02, len(clean_pos))
#
#
#plt.figure(figsize=(6,4))
#plt.plot(time, move_pos, linewidth=1.5)
#plt.legend(labels=['x', 'y', 'z'], loc='best')
#
#plt.figure(figsize=(6,4))
#plt.plot(time, clean_pos, linewidth=1.5)
#plt.legend(labels=['x', 'y', 'z'], loc='best')
#
#plt.figure(figsize=(6,4))
#plt.plot(time, clean_pos[:,1], linewidth=1.5)
#plt.legend(labels=['y'], loc='best')
#
plt.figure(figsize=(6,4))
plt.plot(time, ob_force, linewidth=1.5)
plt.plot(time, filter_force, linewidth=1.5)
plt.legend(labels=['estimated force', 'filtered force'], loc='best')
# plt.show()
#plt.savefig('tmp1.png', dpi=120, bbox_inches='tight')

mydmp = MyDmp()
mydmp.set_num_bf(2000)
mydmp.tau = 0.5
mydmp.learn_weights_from_file('./clean/filter_force.txt')
mydmp.reset_states()

num_iter = len(filter_force)
mydmp.tau = mydmp.tau * 1000 / num_iter
pos = np.zeros(num_iter)
vec = np.zeros(num_iter)
acc = np.zeros(num_iter)
# run
for k in range(0, num_iter):
    [y, dy, ddy] = mydmp.run(mydmp.y) # if input is mydmp.y, it means that the trajectory tracking is ideal.
    pos[k] = y
    vec[k] = dy
    acc[k] = ddy



plt.figure(figsize=(6,4))
plt.plot(time, pos, linewidth=1.5)
plt.plot(time, filter_force, linewidth=1.5)
plt.legend(labels=['generalized force', 'demonstrated force'], loc='best')
plt.title("Generalized Contact Force") 
plt.xlabel('Time (s)') 
plt.ylabel('Force (N)') 
# plt.show()
plt.savefig('Generalized contact force', dpi=300, bbox_inches='tight')


print(mydmp.goal)

np.savetxt('./clean/e_force.txt', pos)
#time_b = np.linspace(0, 0.02 * len(clean_pos) * 1.5 - 0.02, len(clean_pos) * 1.5)
#
#mydmp = MyDmp()
#mydmp.set_num_bf(1000)
#mydmp.tau = 0.5
#mydmp.learn_weights_from_file('./clean/filter_force.txt')
#mydmp.reset_states()
#
#num_iter = len(time_b) 
#mydmp.tau = mydmp.tau * 1000 / num_iter
#pos = np.zeros(num_iter)
#vec = np.zeros(num_iter)
#acc = np.zeros(num_iter)
## run
#for k in range(0, num_iter):
#    [y, dy, ddy] = mydmp.run(mydmp.y) # if input is mydmp.y, it means that the trajectory tracking is ideal.
#    pos[k] = y
#    vec[k] = dy
#    acc[k] = ddy
#
#
#
#plt.figure(figsize=(6,4))
#plt.plot(time_b, pos, linewidth=1.5)
#plt.plot(time, filter_force, linewidth=1.5)
#
#print(mydmp.goal)
