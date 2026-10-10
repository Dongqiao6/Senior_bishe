import rospy
from std_msgs.msg import Float64MultiArray
# pyqtgraph
import pyqtgraph as pg
import numpy as np

if __name__ == '__main__':
    # data params
    N = 200
    datus = np.zeros((N, 9))
    p = 0
    # plotter
    app = pg.mkQApp()
    win = pg.GraphicsWindow()
    win.setWindowTitle("Plotter")
    win.resize(1400, 850)
    curves = []
    for i in range(9):
        if i % 3 == 0:
            win.nextRow()
        p = win.addPlot()
        p.showGrid(x=True, y=True)
        if i == 7:
            p.setRange(xRange=[0, N-1], yRange=[-10, 10], padding=0)
        else:
            p.setRange(xRange=[0, N-1], yRange=[-1, 1], padding=0)
        p.setLabels(left='y', bottom='x', title='title')
        curve = p.plot(pen='y')
        curves.append(curve)
    
    # 1. define callback function
    def callback(data):
        mData = data.data
        # update datus
        for i in range(9): 
            print mData     
            if p < N:
                datus[p, i] = mData[i]
            else:
                datus[:-1, i] = datus[1:, i]
                datus[-1, i] = mData[i]
            curves[i].setData(datus[:,i])


    rospy.init_node('listener', anonymous=True)
    # 2. use 'callback' to receive info.
    rospy.Subscriber("sender", Float64MultiArray, callback)
    app.exec_()


