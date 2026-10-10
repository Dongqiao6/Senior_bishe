import rospy
from std_msgs.msg import Float64MultiArray
import baxter_interface
import numpy as np

def sender():

    # 1. creater publisher
    pub = rospy.Publisher("sender", Float64MultiArray, queue_size=10)
    rospy.init_node("sender", anonymous=True)
    left_limb = baxter_interface.Limb('left')
    # 2. set rate
    rate = rospy.Rate(10)
    while not rospy.is_shutdown():
        endpoint_effort = left_limb.endpoint_effort()
        force = endpoint_effort["force"]
        torque = endpoint_effort["torque"]
        val = Float64MultiArray()
        val.data.append(force.x)
        val.data.append(force.y)
        val.data.append(force.z)
        val.data.append(torque.x)
        val.data.append(torque.y)
        val.data.append(torque.z)
        rospy.loginfo(val)
    # 3. publish
        pub.publish(val)
        rate.sleep()

if __name__ == '__main__':
    print "Start"
    try:
        sender()
    except rospy.ROSInternalException:
        print "Error"