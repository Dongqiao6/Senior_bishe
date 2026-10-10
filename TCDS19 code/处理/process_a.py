import numpy as np
import matplotlib.pyplot as plt
import re

angle = np.loadtxt('./angle.txt')
pos = np.loadtxt('./pos.txt')
force = np.loadtxt('./force.txt')
# ob_force = np.loadtxt('./ob_force.txt')
ob_force = np.zeros((len(force), 1))
filter_force = np.zeros((len(force), 1))

ff = open('./ob_force.txt')
for i, line in enumerate(ff, 0):
    num = float(re.findall(r"\d+\.?\d*",line)[0])
    ob_force[i, 0] = num

ff = open('./filter_force.txt')
for i, line in enumerate(ff, 0):
    num = float(re.findall(r"\d+\.?\d*",line)[0])
    filter_force[i, 0] = num
    
time = np.linspace(0, 0.02 * len(angle) - 0.02, len(angle))

plt.figure(figsize=(6,4))

start = 270
end = 750
r = range(start, end)
r1 = range(start, 520)
r2 = range(520, end)

#plt.plot(time[r], force[r, 2], linewidth=1.5)
plt.plot(time[r2], ob_force[r2, 0]-55, linewidth=1.5)
plt.plot(time[r2], filter_force[r2, 0]-55, linewidth=1.5)
# plt.ylim((-1,1.2))
plt.legend(labels=['estimated force', 'filtered force'], loc='best')
plt.title("Contact force") 
plt.xlabel('Time (s)') 
plt.ylabel('Force (N)') 
# plt.show()
plt.savefig('Contact force.png', dpi=300, bbox_inches='tight')



#plt.figure(figsize=(6,4))
#
#plt.plot(time[r], pos[r,2], linewidth=1.5)
## plt.ylim((-1,1.2))
#plt.legend(labels=['z'], loc='upper right')
## plt.show()
#plt.savefig('tmp2.png', dpi=120, bbox_inches='tight')

plt.figure(figsize=(6,4))

plt.plot(time[r], pos[r,:], linewidth=1.5)
#plt.xlim((5,18))
plt.legend(labels=['x', 'y', 'z'], loc='upper right')
# plt.show()
plt.title("Demonstration Motion") 
plt.xlabel('Time (s)') 
plt.ylabel('Position (m)') 
plt.savefig('Demonstration Motion.png', dpi=300, bbox_inches='tight')

np.savetxt('./move/pos.txt', pos[r1, :])
np.savetxt('./clean/pos.txt', pos[r2, :])

np.savetxt('./move/ob_force.txt', ob_force[r1, 0]-55)
np.savetxt('./clean/ob_force.txt', ob_force[r2, 0]-55)

np.savetxt('./move/filter_force.txt', filter_force[r1, 0]-55)
np.savetxt('./clean/filter_force.txt', filter_force[r2, 0]-55)


