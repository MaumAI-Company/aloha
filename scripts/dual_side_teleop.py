#!/usr/bin/env python3

import argparse
import signal
from functools import partial

from aloha.constants import (
    DT_DURATION,
    LEADER2FOLLOWER_JOINT_FN,
    TELEOP_MOVING_TIME,
)
from aloha.robot_utils import (
    disable_gravity_compensation,
    opening_ceremony,
    torque_on,
)
from interbotix_common_modules.common_robot.robot import (
    create_interbotix_global_node,
    get_interbotix_global_node,
    robot_shutdown,
    robot_startup,
)
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from interbotix_xs_msgs.msg import JointSingleCommand
import rclpy


# opening_ceremony is now imported from aloha.robot_utils (shared implementation)


def signal_handler(sig, frame, leader_bot_left, leader_bot_right):
    print('\nCtrl+C received — disabling gravity compensation and torquing on leader arms...')
    try:
        disable_gravity_compensation(leader_bot_left)
        disable_gravity_compensation(leader_bot_right)
        torque_on(leader_bot_left)
        torque_on(leader_bot_right)
    except Exception as e:
        print(f'Warning: cleanup failed: {e}')
    exit(1)


def main(args: dict) -> None:
    gravity_compensation = args.get('gravity_compensation', False)

    node = create_interbotix_global_node('aloha')
    follower_bot_left = InterbotixManipulatorXS(
        robot_model='vx300s',
        robot_name='follower_left',
        node=node,
        iterative_update_fk=False,
    )
    follower_bot_right = InterbotixManipulatorXS(
        robot_model='vx300s',
        robot_name='follower_right',
        node=node,
        iterative_update_fk=False,
    )
    leader_bot_left = InterbotixManipulatorXS(
        robot_model='wx250s',
        robot_name='leader_left',
        node=node,
        iterative_update_fk=False,
    )
    leader_bot_right = InterbotixManipulatorXS(
        robot_model='wx250s',
        robot_name='leader_right',
        node=node,
        iterative_update_fk=False,
    )

    signal.signal(
        signal.SIGINT,
        partial(
            signal_handler,
            leader_bot_left=leader_bot_left,
            leader_bot_right=leader_bot_right,
        ),
    )

    robot_startup(node)

    disable_gravity_compensation(leader_bot_left)
    disable_gravity_compensation(leader_bot_right)

    opening_ceremony(
        leader_bot_left,
        leader_bot_right,
        follower_bot_left,
        follower_bot_right,
        moving_time=TELEOP_MOVING_TIME,
        gravity_compensation=gravity_compensation,
    )

    # Teleoperation loop
    gripper_left_command = JointSingleCommand(name='gripper')
    gripper_right_command = JointSingleCommand(name='gripper')
    while rclpy.ok():
        # sync joint positions
        leader_left_state_joints = leader_bot_left.core.joint_states.position[:6]
        leader_right_state_joints = leader_bot_right.core.joint_states.position[:6]
        follower_bot_left.arm.set_joint_positions(leader_left_state_joints, blocking=False)
        follower_bot_right.arm.set_joint_positions(leader_right_state_joints, blocking=False)
        # sync gripper positions
        gripper_left_command.cmd = LEADER2FOLLOWER_JOINT_FN(
            leader_bot_left.core.joint_states.position[6]
        )
        gripper_right_command.cmd = LEADER2FOLLOWER_JOINT_FN(
            leader_bot_right.core.joint_states.position[6]
        )
        follower_bot_left.gripper.core.pub_single.publish(gripper_left_command)
        follower_bot_right.gripper.core.pub_single.publish(gripper_right_command)
        # sleep DT
        get_interbotix_global_node().get_clock().sleep_for(DT_DURATION)

    robot_shutdown(node)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-g', '--gravity_compensation',
        action='store_true',
        help='If set, gravity compensation will be enabled for the leader robots when teleop starts.',
    )
    main(vars(parser.parse_args()))
