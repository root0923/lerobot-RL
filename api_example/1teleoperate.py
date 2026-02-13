# TODO 下面脚本对应的command:
# lerobot-teleoperate --robot.type=so101_follower --robot.port=/dev/tty.usbmodem58760431541  --robot.id=my_awesome_follower_arm --teleop.type=so101_leader --teleop.port=/dev/tty.usbmodem58760431551 --teleop.id=my_awesome_leader_arm  

# lerobot-teleoperate \
#     --robot.type=so101_follower \
#     --robot.port=/dev/tty.usbmodem58760431541 \
#     --robot.id=my_awesome_follower_arm \
#     --teleop.type=so101_leader \
#     --teleop.port=/dev/tty.usbmodem58760431551 \
#     --teleop.id=my_awesome_leader_arm


from lerobot.teleoperators.so_leader import SO101LeaderConfig, SO101Leader
from lerobot.robots.so_follower import SO101FollowerConfig, SO101Follower

robot_config = SO101FollowerConfig(
    port="/dev/tty.usbmodem58760431541",
    id="my_red_robot_arm",
)

teleop_config = SO101LeaderConfig(
    port="/dev/tty.usbmodem58760431551",
    id="my_blue_leader_arm",
)

robot = SO101Follower(robot_config)
teleop_device = SO101Leader(teleop_config)
robot.connect()
teleop_device.connect()

while True:
    action = teleop_device.get_action()
    robot.send_action(action)