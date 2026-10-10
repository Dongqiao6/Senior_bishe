# -*- coding: utf-8 -*-

# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 12:54:28 2019

@author: CChen
"""
from scipy import interpolate
import numpy as np
import matplotlib.pyplot as plt
from dmp import MyDmp


move_pos = np.loadtxt('./move/pos.txt')
clean_pos = np.loadtxt('./clean/pos.txt')

ob_force = np.loadtxt('./clean/ob_force.txt')
filter_force = np.loadtxt('./clean/filter_force.txt')

np.savetxt('./move/pos_x.txt', move_pos[:,0])
np.savetxt('./move/pos_y.txt', move_pos[:,1])
np.savetxt('./move/pos_z.txt', move_pos[:,2])

np.savetxt('./clean/pos_x.txt', clean_pos[:,0])
np.savetxt('./clean/pos_y.txt', clean_pos[:,1])
np.savetxt('./clean/pos_z.txt', clean_pos[:,2])
    
time = np.linspace(0, 0.02 * len(move_pos) - 0.02, len(move_pos))



dmp1 = MyDmp()
#dmp1.set_num_bf(100)
#dmp1.tau = 0.1
dmp1.learn_weights_from_file('./move/pos_y.txt')
dmp1.goal = -0.086
dmp1.reset_states()

num_iter = 1000
#num_iter = len(time)
#dmp1.tau = dmp1.tau * 1000 / num_iter
pos = np.zeros(num_iter)
vec = np.zeros(num_iter)
acc = np.zeros(num_iter)
# run
for k in range(0, num_iter):
    [y, dy, ddy] = dmp1.run(dmp1.y) # if input is mydmp.y, it means that the trajectory tracking is ideal.
    pos[k] = y
    vec[k] = dy
    acc[k] = ddy

size_demo = np.size(pos)
index = np.linspace(1, len(time), size_demo)
f_demo = interpolate.interp1d(index, pos, kind = 'quadratic')
index = np.linspace(1, len(time), len(time))
pos = f_demo(index)

plt.figure(figsize=(6,4))
plt.plot(time, move_pos[:,1], linewidth=1.5)
plt.plot(time, pos, linewidth=1.5)

np.savetxt('./move/e_pos_y.txt', pos)

print(dmp1.goal)

plt.legend(labels=['demonstration', 'generalized motion'], loc='best')
plt.title("MOVE motion in y direction") 
plt.xlabel('Time (s)') 
plt.ylabel('Position (m)') 
# plt.show()
plt.savefig('MOVE motion in y direction', dpi=300, bbox_inches='tight')

#####################################################################
time = np.linspace(0, 0.02 * len(clean_pos) - 0.02, len(clean_pos))
dmp1 = MyDmp()
dmp1.set_num_bf(200)
dmp1.tau = 0.5
dmp1.learn_weights_from_file('./clean/pos_y.txt')
dmp1.start = -0.086
dmp1.reset_states()

num_iter = 1000
#num_iter = len(time)
#dmp1.tau = dmp1.tau * 1000 / num_iter
pos = np.zeros(num_iter)
vec = np.zeros(num_iter)
acc = np.zeros(num_iter)
# run
for k in range(0, num_iter):
    [y, dy, ddy] = dmp1.run(dmp1.y) # if input is mydmp.y, it means that the trajectory tracking is ideal.
    pos[k] = y
    vec[k] = dy
    acc[k] = ddy

size_demo = np.size(pos)
index = np.linspace(1, len(time), size_demo)
f_demo = interpolate.interp1d(index, pos, kind = 'quadratic')
index = np.linspace(1, len(time), len(time))
pos = f_demo(index)

plt.figure(figsize=(6,4))
plt.plot(time, clean_pos[:,1], linewidth=1.5)
plt.plot(time, pos, linewidth=1.5)

plt.legend(labels=['demonstration', 'generalized motion'], loc='best')
plt.title("CLEAR motion in y direction") 
plt.xlabel('Time (s)') 
plt.ylabel('Position (m)') 
# plt.show()
plt.savefig('CLEAR motion in y direction', dpi=300, bbox_inches='tight')

print(dmp1.goal)

np.savetxt('./clean/e_pos_y.txt', pos)