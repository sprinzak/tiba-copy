"""
o-O-o o-O-o o--o    O
  |     |   |   |  / \
  |     |   O--o  o---o
  |     |   |   | |   |
  o   o-O-o o--o  o   o

Painting robot utils.
© Daniel Berio (@colormotor) 2023 - ...

interface - Abstracts the interface with the Franka Emika robot
Uses PandaPy (https://github.com/JeanElsner/panda-py) as a layer on top of libfranka
"""

import importlib

import numpy as np
import os, sys, time, copy
import traceback
import yaml
import pdb
import roboticstoolbox as rtb
from spatialmath import SE3, SO3, UnitQuaternion
from spatialmath.base import trnorm
import cv2
from collections import namedtuple
import swift
from PIL import Image
from easydict import EasyDict as edict
import threading
import queue
import multiprocessing

from . import ilqr, config, drawing_pad, robot
from . import trajectory_utils as tu
from . import utils, geom, ui
from . import matplotlyb as ply

import warnings


from importlib import reload

# reload(ilqr)
reload(drawing_pad)

cfg = config.cfg

state = lambda: None
state.has_ros = False

STATUS_IDLE = "idle"
STATUS_PROCESSING = "processing"
STATUS_EXECUTING = "executing"

rosloader = importlib.find_loader("rospy")
# Load ROS if available, not strictly necessary if not using robot
if rosloader is not None:
    print("Loading ros")
    import rospy
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Float64MultiArray
    from std_msgs.msg import Time
    from std_msgs.msg import Header
    from std_msgs.msg import Duration

    state.has_ros = True

# jrosloader = importlib.find_loader('jupyros')
# if jrosloader is not None:
#     import jupyros as jros


class FrankaButton:
    """Keeps track of the state of a robot button, given its name"""

    def __init__(self, button="circle"):
        self.button = button
        self.state = False

    def __call__(self, event):
        if not self.button in event:
            return False
        res = False
        if not self.state and event[self.button]:
            res = True
        self.state = event[self.button]
        return res


class PositionEditor:
    def __init__(self, positions_path):
        try:
            self.positions = utils.load_json(positions_path)
        except Exception as e:
            print(e)
            self.positions = {}

        self.positions_path = positions_path
        self.new_position_name = "Insert name"
        self.cur_position = -1

    def get_cur_position(self):
        names = list(self.positions.keys())
        if self.cur_position < 0 or self.cur_position >= len(names):
            return {}
        return self.positions[names[self.cur_position]]

    def get_position(self, name):
        if name not in self.positions:
            return None
        return self.positions[name]

    def save_positions(self):
        if not self.positions:
            return
        print(self.positions)
        utils.save_json(self.positions, self.positions_path)

    def add_position(self, name, q):
        if not name:
            print("No name")
            return

        if name not in self.positions:
            self.positions[name] = list(q)
            self.save_positions()
        else:
            print("Motion already exists")

    def delete_position(self, name):
        if name in self.positions:
            self.positions.pop(name)
            self.cur_position = -1
            self.save_positions()
        else:
            print("Position does not exist")

    def set_cur_position(self, name):
        if name not in self.positions.keys():
            print("Motion %s does not exist" % name)
            self.cur_position = -1
            return False
        self.cur_position = list(self.positions.keys()).index(name)
        print("Cur position set to %s" % list(self.positions.keys())[self.cur_position])
        return True

    def gui(self, imgui, itiba, show_motions=False):

        names = list(self.positions.keys())
        if self.cur_position >= len(names):
            self.cur_position = -1

        ui.imgui_text_separator("Key positions")
        clicked, self.cur_position = imgui.list_box(
            "Position Label", self.cur_position, names
        )
        if clicked:
            print(self.cur_position)

        if imgui.button("Add Position"):
            imgui.open_popup("Add position")

        if self.get_cur_position():
            imgui.same_line()
            if imgui.button("Del"):
                self.delete_position(names[self.cur_position])

        res = ""
        if self.get_cur_position():
            # print("Selected position")
            imgui.same_line()
            if ui.imgui_color_button("Go"):
                q = self.get_cur_position()
                itiba.goto_joint_position(q)
                res = "goto:" + names[self.cur_position]

        imgui.set_next_window_size([300, 200])
        opened, _ = imgui.begin_popup_modal("Add position")
        if opened:
            imgui.text("Select name")
            changed, self.new_position_name = imgui.input_text(
                "", self.new_position_name, 512
            )

            if imgui.button("OK"):
                self.add_position(self.new_position_name, itiba.robot.q)
                imgui.close_current_popup()
            imgui.same_line()
            if imgui.button("Cancel"):
                imgui.close_current_popup()
            imgui.end_popup()

        return res  #


class Motion:
    def __init__(self, Qs, dQs, grasp=None, is_drawing=False):
        self.Qs = list(Qs)
        self.dQs = list(dQs)
        self.grasp = grasp
        self.is_drawing = is_drawing


class WaitForDone:
    def __init__(self, itiba):
        self.itiba = itiba

    def __enter__(self):
        self.itiba.server_busy = True

    def __exit__(self, exception_type, exception_value, exception_traceback):
        print("Waiting for response")

        def print_same_line(s):
            sys.stdout.write("\r" + str(s))

        iter_chars = ["-", "/", "-", "\\"]
        i = 0
        while self.itiba.server_busy:
            print_same_line(iter_chars[i % len(iter_chars)])
            time.sleep(0.2)  # 05)
            i += 1
        resp = self.itiba.response
        if type(resp) != str:
            resp = "".join(resp)
        if resp.lower() == "error":
            raise ValueError
        print("Done")


def ros_camera_info_to_cv(cam_info):
    # Camera matrix (3x3)
    camera_matrix = np.array(cam_info.K).reshape(3, 3)

    # Distortion coefficients
    distortion_coefficients = np.array(cam_info.D)

    return camera_matrix, distortion_coefficients


class TibaHandeye:
    def __init__(self, ros_config_path):
        try:
            with open(os.path.expanduser(ros_config_path), "r") as f:
                self.config = yaml.load(f, Loader=yaml.FullLoader)
                c = self.config["transformation"]
                posorn = np.array(
                    [c["x"], c["y"], c["z"], c["qw"], c["qx"], c["qy"], c["qz"]]
                )
                self.hand_to_camera = tu.to_pose(posorn)
            loaded_config = True
        except FileNotFoundError as e:
            loaded_config = False
            self.hand_to_camera = None
            print(e)
            print("Could not load hand to camera")

        # Init ros subscribers
        self.aruco_frame = None
        self.cam_image = None
        self.cam_info = None
        self.cam_frame = None
        self.aruco_debug = ""
        # Hack for camera misalignment
        self.fudge_offset = [9, 0]
        if state.has_ros and loaded_config:
            print("Loading handeye info")
            from geometry_msgs.msg import PoseStamped
            from sensor_msgs.msg import Image as msg_Image
            from visualization_msgs.msg import Marker
            from sensor_msgs.msg import CameraInfo

            def aruco_pose_callback(msg):
                self.aruco_debug = "\nPose callback, no cam frame"

                if self.cam_frame is None:
                    return

                self.aruco_debug = "\Pose callback, with cam frame"

                position = msg.pose.position
                orientation = msg.pose.orientation
                posorn = np.array(
                    [
                        position.x,
                        position.y,
                        position.z,
                        orientation.w,
                        orientation.x,
                        orientation.y,
                        orientation.z,
                    ]
                )
                if self.aruco_frame is None:
                    self.aruco_debug = "\Pose callback, setting frame"
                    self.aruco_frame = self.cam_frame @ np.array(tu.to_pose(posorn))

            if False:  # jupyter:
                if jrosloader is None:
                    print("Could not load jupyter ros")
                    rospy_cur = rospy
                else:
                    rospy_cur = jros
            else:
                rospy_cur = rospy

            rospy_cur.Subscriber("/aruco_single/pose", PoseStamped, aruco_pose_callback)
            print("Subscribed to aruco marker")

            def got_image(data):
                im = np.frombuffer(data.data, dtype=np.uint8).reshape(
                    data.height, data.width, -1
                )
                self.cam_image = im

            # print(data.shape)
            rospy_cur.Subscriber("/camera/color/image_raw", msg_Image, got_image)
            print("Subscribed to realsense")

            def camera_info_callback(msg):
                self.cam_info = msg

            rospy_cur.Subscriber(
                "/camera/color/camera_info", CameraInfo, camera_info_callback
            )
            print("Subscribed to camera info")

    def is_valid(self):
        return (
            self.cam_info is not None
            and self.hand_to_camera is not None
            and self.cam_image is not None
            and self.aruco_frame is not None
        )

    def update(self, interface):
        if self.hand_to_camera is None:
            print("No hand to camera")
            return
        q = interface.robot.q
        hand_frame = np.array(
            interface.robot.fkine(q, start="tiba_link0", end="tiba_hand")
        )
        self.cam_frame = hand_frame @ np.array(self.hand_to_camera)

    def draw_gl(self, interface, v3d):
        if not self.is_valid():
            return

        v3d.frame(self.cam_frame, alpha=0.5, scale=0.1)

        if self.aruco_frame is not None:
            h = 50 / 1000
            v3d.frame(self.aruco_frame, alpha=1, scale=h)

            ax = self.aruco_frame[:3, 0]
            ay = self.aruco_frame[:3, 1]
            p = self.aruco_frame[:3, 3]
            v3d.color(1, 0, 1)
            pts = [
                p - ax * h - ay * h,
                p + ax * h - ay * h,
                p + ax * h + ay * h,
                p - ax * h + ay * h,
            ]
            v3d.polyline(pts, closed=True)

            vo = 105 / 1000
            hw = 290 / 2000
            ph = 410 / 1000
            pts = [
                p - ay * vo - ax * hw,
                p - ay * vo + ax * hw,
                p - ay * vo + ax * hw - ay * ph,
                p - ay * vo - ax * hw - ay * ph,
            ]
            v3d.polyline(pts, closed=True)

    def project_points(self, pts, space="world", fudge=True):
        pts = np.array(pts)
        inv_cam = np.linalg.inv(self.cam_frame)
        aruco_frame_eye = inv_cam @ self.aruco_frame
        aruco_frame_eye_inv = np.linalg.inv(aruco_frame_eye)
        rot = aruco_frame_eye[:3, :3]
        pos = aruco_frame_eye[:3, 3]
        cam_matrix, distortion = ros_camera_info_to_cv(self.cam_info)
        if space == "eye":
            points_eye = np.array(pts)
        elif space == "aruco":
            # print(pts)
            points_eye = np.array([geom.tsm(aruco_frame_eye, p) for p in pts])
        else:  # world
            points_eye = np.array([geom.tsm(inv_cam, p) for p in pts])
        points_aruco = geom.tsm(aruco_frame_eye_inv, points_eye)
        projected_points, _ = cv2.projectPoints(
            points_aruco, rot, pos, cam_matrix, distortion
        )
        projected_points = [p[0] for p in projected_points]
        if fudge:
            projected_points = [P + self.fudge_offset for P in projected_points]
        return projected_points


class TibaInterface:
    def __init__(
        self,
        panda=None,
        gripper=None,
        init_node="",
        pad_path="drawing_pad.json",
        scripts_file="motions/motions.yaml",
        positions_path="key_positions.json",
        tools_path="tools.json",
        plot_path="trajectory.png",
        handeye_config_path="panda_eye_hand_calib_eye_on_hand.yaml",
        base_path="./../robots/tiba/settings",
        drawing_orientation_stiffness=1,
        script_orientation_stiffness=1,
    ):

        if not os.path.isdir(base_path):
            base_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), base_path
            )
            print("base path:", base_path)
        self.base_path = base_path
        pad_path = os.path.join(base_path, pad_path)
        scripts_file = os.path.join(base_path, scripts_file)
        handeye_config_path = os.path.join(base_path, handeye_config_path)
        positions_path = os.path.join(base_path, positions_path)
        tools_path = os.path.join(base_path, tools_path)

        self.drawing_orientation_stiffness = drawing_orientation_stiffness
        self.script_orientation_stiffness = script_orientation_stiffness
        self.editor = PositionEditor(positions_path)
        self.pad = drawing_pad.DrawingPad(pad_path)
        self.pad.load()
        self.pad.update()

        self.safe_mode = True
        self.trajectory_status = True

        self.robot = robot.TibaRobot(pad_pose=self.pad.get_pose_rec())
        self.collision_robot = robot.TibaRobot(pad_pose=self.pad.get_pose_rec())
        self.robot.q = self.robot.home
        self.debug_q = None
        self.grasped = False
        self.tools_path = tools_path
        self.plot_path = plot_path
        self.panda = panda
        self.gripper = gripper
        self.grasping_state = False
        self.log = []
        self.motions = []

        self.swift_env = None
        self.viser_server = None

        # For execute_proc (ros background thread)
        self._exec_thread = None
        self._exec_done_evt = threading.Event()
        self._exec_error = False
        self._exec_stop = False

        # For simulate_proc
        self._sim_proc = None
        self._sim_req = None
        self._sim_resp = None
        self._sim_job_id = 0
        self._sim_done_id = 0
        self.viser_pts = np.empty((0, 3))

        # # For async viser
        self._viser_proc = None
        self._viser_req = None
        self._viser_resp = None
        self._viser_job_id = 0
        self._viser_done_id = 0

        # self.Qs = []
        # self.dQs = []
        self.reload_tools()

        self.cup_pos = np.array([0.1176777, -0.40658198, 0.10431843])

        # Assume not in proramming mode
        self.programming = False

        # Load scripted motion path
        self.scripts = {}
        self.scripts_file = scripts_file
        self.reload_scripts()

        self.server_busy = False
        self.response = "Done"

        self.status = STATUS_IDLE

        self.recorded_Qs = []
        self.recorded_dQs = []

        if state.has_ros:
            print("#################################################")
            print("STARTING UP ROS, IF THIS HANGS CTRL-C TO CONTINUE")
            if False:  # jupyter:
                if rosloader is None:
                    print("Could not load jupyter ros")
                    rospy_cur = rospy
                else:
                    rospy_cur = jros
            else:
                rospy_cur = rospy

            try:
                if init_node:
                    # This will be initialized in a client setting
                    print("Initializing node", init_node)
                    rospy.init_node(init_node, anonymous=True, log_level=rospy.ERROR)
                    rospy_cur.Subscriber("/tiba/q", JointState, self.state_callback)
                    rospy_cur.Subscriber("/tiba/qdone", JointState, self.qdone_callback)
                    rospy_cur.Subscriber(
                        "/tiba/executed_traj",
                        JointTrajectory,
                        self.executed_traj_callback,
                    )
                    # Response from server. We use the joint state message to see if a motion is done,
                    # (with name "Done") so we also update joint states with it.
                    rospy_cur.Subscriber(
                        "/tiba/response", String, self.response_callback
                    )
                print("Creating subscribers and publisher")
                self.msg_pub = rospy_cur.Publisher("/tiba/msg", String, queue_size=10)
                self.jtraj_pub = rospy_cur.Publisher(
                    "/tiba/jtraj", JointTrajectory, queue_size=10
                )
                self.jpos_pub = rospy_cur.Publisher(
                    "/tiba/jpos", JointState, queue_size=10
                )
                self.send_msg("start: Tiba sketch connecting")
                # rospy.Subscriber('/tiba/response', String, self.response_callback)
                # rospy.Subscriber('/tiba/q', JointState, self.state_callback)
                # rospyrospy.init_node('motion_generator', log_level=rospy.ERROR, anonymous=True) #
                # self.send_msg('start: Tiba sketch connecting')
                print("Init handeye coordination")
                self.handeye = TibaHandeye(handeye_config_path)  # jupyter=jupyter)
            except rospy.exceptions.ROSException as e:
                print("Ros issue, disabling")
                state.has_ros = False
                self.handeye = None
        else:
            print("No ros")
            self.handeye = None
        print("end interface init")
        # self.ros_thread_running = False
        # self.ros_thread = None

    def __del__(self):
        pass
        # if self.ros_thread is not None:
        #     self.ros_thread_running = False
        #     self.ros_thread.join()

    # def _ros_thread(self):
    #     #rospy.spin()
    #     while not rospy.core.is_shutdown() and self.ros_thread_running:
    #         rospy.rostime.wallsleep(0.1)

    # def subscribe_to_state(self):
    #     rospy.Subscriber('/tiba/q', JointState, self.state_callback)

    #     # from threading import Thread
    #     # if not self.has_ros():
    #     #     return
    #     # print("Starting ros thread")
    #     # self.ros_thread = Thread(target=self._ros_thread)
    #     # self.ros_thread_running = True
    #     # self.ros_thread.start()

    def reload_tools(self):
        self.tools = utils.load_json(self.tools_path)
        print("Reloaded tools")
        print(self.tools)

    def print_available_tools(self):
        self.reload_tools()
        print("Available tools:")
        print(self.tools.keys())

    def print_available_positions(self):
        print("Available key positions:")
        print(self.editor.positions.keys())

    def print_available_scripts(self):
        print("Available scripts:")
        print(self.scripts.keys())

    def handeye_valid(self):
        return self.handeye is not None and self.handeye.is_valid()

    def shutdown(self):
        self.stop_exec_proc()
        self.stop_sim_proc()
        pass
        # if self.has_ros():
        #    rospy.signal_shutdown('Closing Tiba interface')

    def has_ros(self):
        return state.has_ros

    def send_msg(self, data):
        if not self.has_ros():
            return
        print("Sending msg", data)
        self.msg_pub.publish(data)

    def clear_aruco(self):
        self.update_handeye()
        if self.handeye is not None:
            self.handeye.aruco_frame = None

    def update_handeye(self):
        if self.handeye is not None:
            self.handeye.update(self)

    # def prepend_approach(self, Qs, dQs):

    def send_joint_trajectory(self, Qs, dQs, check=True):
        # if Qs is None:
        #     Qs = self.Qs
        # if dQs is None:
        #     dQs = self.dQs
        if check:
            self.trajectory_status = self.robot.check_joint_trajectory(Qs, dQs)
            if not self.trajectory_status:
                print("Joint trajectory exceeds safety limits, plotting")
                ilqr.plot_trajectory_stats(self.robot, Qs, dQs)

                return

        jtraj = JointTrajectory()
        jtraj.header = Header()
        jtraj.header.stamp = rospy.Time.now()
        jtraj.joint_names = [
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        ]
        for i, (q, dq) in enumerate(zip(Qs, dQs)):
            p = JointTrajectoryPoint()
            p.positions = q
            p.velocities = dq
            # p.time_from_start = Duration(0, int(1e+9*cfg.robot_dt*i))
            jtraj.points.append(p)
        self.jtraj_pub.publish(jtraj)
        rospy.loginfo("Sent joint trajectory")

    def wait(self):
        return WaitForDone(self)

    def send_joint_pos(self, q):
        p = JointState()
        p.position = q
        self.jpos_pub.publish(p)
        rospy.loginfo("Sent joint position")

    def executed_traj_callback(self, data):
        rospy.loginfo(
            rospy.get_caller_id()
            + "Robot executed joint trajectory with %d points" % (len(data.points))
        )
        Qs = [p.positions for p in data.points]
        dQs = [p.velocities for p in data.points]
        self.recorded_Qs = Qs
        self.recorded_dQs = dQs

    def response_callback(self, data):
        print("Received response: ", data.data)
        # if data.data == 'Done':
        #     self.server_busy = False

    def qdone_callback(self, data):
        self.robot.q = np.array(data.position)
        self.debug_q = np.array(data.position)
        self.server_busy = False
        self.response = data.name

    def state_callback(self, data):
        self.robot.q = np.array(data.position)
        self.debug_q = np.array(data.position)
        # self.debug_state = data.name
        # if 'Done' in data.name:
        #     #print("Received done joint state")
        #     self.server_busy = False

    def launch_simulator(self):
        env = swift.Swift()
        env.launch(realtime=True)
        env.add(self.robot)

    def clear(self):
        self.motions = []
        # self.Qs = []
        # self.dQs = []

    def reload_scripts(self):
        if os.path.exists(self.scripts_file):
            with open(self.scripts_file, "r") as f:
                try:
                    self.scripts = yaml.safe_load(f)
                except Exception as e:
                    print(e)
                    # self.scripts = {}
        else:
            self.scripts = {}

    def get_last_planned_cfg(self):
        Qs, _ = self.get_planned_joint_trajectory()
        return Qs[-1]

    def get_planned_joint_trajectory(self, motions=None):
        if motions is None:
            motions = self.motions
        return (
            sum([m.Qs for m in motions], []),
            sum([m.dQs for m in motions], []),
        )

    # @property
    # def Qs(self):
    #     return sum([m.Qs for m in self.motions], [])

    # @property
    # def dQs(self):
    #     return sum([m.dQs for m in self.motions], [])

    def set_tool(self, tool_dict):
        # Stop sim if running
        # self.stop_viser()
        if self._sim_proc is not None and self._sim_proc.is_alive():
            self._sim_req.put({"cmd": "urdf", "urdf_file": self.robot.urdf_file})

        self.reload_tools()
        # Accept key as input
        if type(tool_dict) == str:
            tool_dict = self.tools[tool_dict]

        self.clear()
        # Setting the tool recreates the robot (and URDF)
        self.robot = robot.TibaRobot(**tool_dict, pad_pose=self.pad.get_pose_rec())
        self.robot.q = self.robot.home
        self.collision_robot = robot.TibaRobot(
            **tool_dict, pad_pose=self.pad.get_pose_rec()
        )
        self.collision_robot.q = self.collision_robot.home
        # Propagate tool paramaters with defaults
        self.tool_info = {
            "offset_mm": 0.0,
            "range_mm": 0.0,
            "min_radius_mm": 1.0,
            "max_radius_mm": 1.0,
        }
        for key, v in tool_dict.items():
            if key in self.tool_info:
                self.tool_info[key] = v
        self.tool_info = edict(self.tool_info)
        # Deprecate this
        # if 'pen_offset_base_mm' in tool_dict:
        #     self.pen_offset_base_mm = tool_dict['pen_offset_base_mm']
        # else:
        #     self.pen_offset_base_mm = 0.0
        # if 'min_radius_mm' in tool_dict:
        #     self.min_radius_mm = tool_dict['min_radius_mm']
        # else:
        #     self.min_radius_mm = 0.0
        # if 'max_radius_mm' in tool_dict:
        #     self.max_radius_mm = tool_dict['max_radius_mm']
        # else:
        #     self.max_radius_mm = 0.0

    def programming_mode(self, flag=True):
        if flag:
            self.send_msg("exec:programming")
        else:
            self.send_msg("exec:execution")

    def set_programming_mode(self, desk, flag):
        """Set the robot in programming mode (internal)
        Urls adapted from https://github.com/TimSchneider42/franky/blob/321a6b3c5cc8fc49b1e4fae9dde0cf130bb03657/franky/robot_web_session.py
        local Desk must have control with:
        desk = panda_py.Desk(hostname, 'colormotor', 'Rapidograph22!')
        if not desk.has_control():
            desk.take_control(True)
            desk.activate_fci()
        """
        if flag:
            url = "/desk/api/operating-mode/programming"
        else:
            url = "/desk/api/operating-mode/execution"
        try:
            desk._request(
                "post",
                url,
                files={"force": True},
                headers={"X-Control-Token": desk._token.token},
            )
        except ConnectionError as e:
            print(e)

    ########## ROS EXEC WORKER PROCESS

    def execute_proc(self):
        """Execute the current motions over ros (non-blocking).
        Publishing and waiting happen in a daemon thread that sleeps on an
        event while the robot moves, so this process stays free to compute
        IK in the meantime. Poll with poll_exec_proc() / wait_exec_done()."""
        if self.panda is not None or not self.has_ros():
            print("execute_proc: only for the ros case, simulating")
            self.simulate_proc()
            return
        if not self.poll_exec_proc():
            print("execute_proc: previous job still running")
            return

        self.status = STATUS_PROCESSING
        motions = self.get_motions_safe()
        if not motions:
            print("Execute: no motions")
            self.status = STATUS_IDLE
            return

        # Safety check + plot in the main thread
        Qs, dQs = self.get_planned_joint_trajectory(motions)
        self.trajectory_status = self.robot.check_joint_trajectory(Qs, dQs)
        if not self.trajectory_status:
            print("Joint trajectory exceeds safety limits, plotting")
            ilqr.plot_trajectory_stats(self.robot, Qs, dQs)
            self.status = STATUS_IDLE
            return

        # Snapshot as plain floats here so the thread does no numpy work
        job = [
            dict(
                grasp=m.grasp,
                Qs=[[float(v) for v in q] for q in m.Qs],
                dQs=[[float(v) for v in dq] for dq in m.dQs],
            )
            for m in motions
        ]
        est_dur = sum(len(m.Qs) for m in motions) * cfg.robot_dt

        self._exec_stop = False
        self._exec_error = False
        self._exec_thread = threading.Thread(
            target=_ros_exec_thread,
            args=(self, job, max(60.0, est_dur * 3.0 + 60.0)),
            daemon=True,
        )
        self._exec_thread.start()
        self.status = STATUS_EXECUTING

    def poll_exec_proc(self):
        """Non-blocking check if the current exec job is done.
        Sets self.status to STATUS_IDLE when finished. Returns True if idle."""
        thread = self._exec_thread
        if thread is not None and not thread.is_alive():
            thread.join(0)
            self._exec_thread = None
            self.response = "Error" if self._exec_error else "Done"
        if self._exec_thread is None:
            if self.status == STATUS_EXECUTING:
                self.status = STATUS_IDLE
            return True
        return False

    def wait_exec_done(self, timeout=None):
        """Block until the current exec job is done (raises ValueError on error)."""
        t0 = time.time()
        while not self.poll_exec_proc():
            if timeout is not None and time.time() - t0 > timeout:
                return False
            time.sleep(0.05)
        if self.response.lower() == "error":
            raise ValueError
        return True

    def stop_exec_proc(self):
        """Stop the background exec thread."""
        self._exec_stop = True
        self._exec_done_evt.set()  # wake it if it is waiting
        if self._exec_thread is not None:
            self._exec_thread.join(timeout=2.0)
            self._exec_thread = None
        if self.status == STATUS_EXECUTING:
            self.status = STATUS_IDLE

    def _exec_ros_blocking(self, motions):
        """Old blocking ros execution (fallback if the worker cannot start)."""
        for motion in motions:
            if motion.grasp is not None:
                with self.wait():
                    self.send_msg(
                        "exec:ungrasp" if motion.grasp is False else "exec:grasp"
                    )
            if len(motion.Qs):
                self.send_msg("exec:trajectory")
                with self.wait():
                    self.send_joint_trajectory(motion.Qs, motion.dQs)
                    self.status = STATUS_EXECUTING
                self.send_msg("exec:trajectory_done")
        print("Finished motion")

    ########## VISER ASYNC SETUP BOT CODE

    ########## VISER SIM WORKER PROCESS

    def _ensure_sim_proc(self):
        """Launch the persistent viser worker process (once)."""
        if self._sim_proc is not None and self._sim_proc.is_alive():
            return
        if self._sim_proc is not None:  # reap dead worker
            self._sim_proc.join(0)
            self._sim_proc = None
        # fork is required: the main script (a py5canvas sketch) is not
        # importable as a module, which the spawn start method would need
        try:
            ctx = multiprocessing.get_context("fork")
        except ValueError:
            ctx = multiprocessing.get_context()
        self._sim_req = ctx.Queue()
        self._sim_resp = ctx.Queue()
        self._sim_job_id = 0
        self._sim_done_id = 0
        self._sim_proc = ctx.Process(
            target=_viser_sim_worker,
            args=(self._sim_req, self._sim_resp, self.robot.urdf_file),
            daemon=True,
        )
        self._sim_proc.start()
        # Wait until the server is up and the urdf is loaded
        while True:
            try:
                kind, _ = self._sim_resp.get(timeout=0.25)
                if kind == "ready":
                    break
            except queue.Empty:
                if not self._sim_proc.is_alive():
                    print("Viser worker failed to start")
                    self._sim_proc = None
                    return

    def simulate_proc(self, stride=8, speed=1.0):
        """Simulate the current trajectories with viser in a separate process.
        Non-blocking: the job is dispatched to a persistent worker which owns
        the viser session, so this process is free (e.g. to compute IK) while
        the motion is animated. Poll with poll_sim_proc() / wait_sim_done()."""
        print("Preprocessing")
        self.status = STATUS_PROCESSING
        motions = [m for m in self.get_motions_safe() if len(m.Qs)]
        if not motions:
            print("Simulate: no motions")
            self.status = STATUS_IDLE
            return

        print("Ensuring simulator")
        self._ensure_sim_proc()
        if self._sim_proc is None:
            print("No simulator! Idling")
            self.status = STATUS_IDLE
            return

        print("Preparing viz data")
        # Pen tip samples for the point cloud (cheap fk, done here)
        Qs = np.vstack([np.asarray(m.Qs, dtype=float) for m in motions])
        pts = np.array([self.robot.pen_tcp_pos(q)[:3] for q in Qs[::10]])
        self.viser_pts = (
            pts if self.viser_pts.size == 0 else np.vstack([self.viser_pts, pts])
        )
        MAX_POINTS = 10000
        if len(self.viser_pts) > MAX_POINTS:
            self.viser_pts = self.viser_pts[-MAX_POINTS:]

        colors = np.zeros((len(self.viser_pts), 3), dtype=np.uint8)
        if len(self.viser_pts) > 1:
            try:
                dists = np.clip(
                    np.asarray(self.pad.dist(self.viser_pts)) / 0.01, 0.0, 1.0
                )
                colors[:, 0] = (239 * dists).astype(np.uint8)
                colors[:, 1] = (191 * dists).astype(np.uint8)
                colors[:, 2] = (4 * dists).astype(np.uint8)
            except Exception as e:
                print("Could not color trajectory points", e)

        # Robot will end up in the last configuration of the last motion
        self.robot.q = np.asarray(motions[-1].Qs[-1])

        print("Running sim process")
        self._sim_job_id += 1
        self._sim_req.put(
            dict(
                cmd="sim",
                job_id=self._sim_job_id,
                motions=[np.asarray(m.Qs, dtype=float) for m in motions],
                points=self.viser_pts,
                colors=colors,
                stride=int(stride),
                speed=float(speed),
                dt=float(cfg.robot_dt),
            )
        )
        self.status = STATUS_EXECUTING

    def poll_sim_proc(self):
        """Non-blocking check if the current sim job is done.
        Sets self.status to STATUS_IDLE when finished. Returns True if idle."""
        if self._sim_proc is None:
            return self._sim_done_id >= self._sim_job_id
        while True:
            try:
                kind, job_id = self._sim_resp.get_nowait()
            except queue.Empty:
                break
            if kind == "done" and job_id is not None:
                self._sim_done_id = max(self._sim_done_id, job_id)
        done = self._sim_done_id >= self._sim_job_id
        if not done and not self._sim_proc.is_alive():
            print("Viser worker process terminated unexpectedly")
            done = True
        if done:
            print("Simulation done")
            if not self._sim_proc.is_alive():
                self._sim_proc = None
            self._sim_done_id = self._sim_job_id
            if self.status == STATUS_EXECUTING:
                self.status = STATUS_IDLE
        return done

    def wait_sim_done(self, timeout=None):
        """Block until the current sim job is done (polls the worker)."""
        t0 = time.time()
        print("Waiting for sim done")
        while not self.poll_sim_proc():
            if timeout is not None and time.time() - t0 > timeout:
                return False

            time.sleep(0.1)  # 05)
        print("Done waiting for sim")
        return True

    def send_sim_q(self, q):
        """Update the configuration shown by the viser worker (if running)."""
        if self._sim_proc is not None and self._sim_proc.is_alive():
            self._sim_req.put({"cmd": "q", "q": np.asarray(q, dtype=float)})

    def stop_sim_proc(self):
        """Shut down the viser worker process."""
        if self._sim_proc is None:
            return
        proc, self._sim_proc = self._sim_proc, None
        try:
            self._sim_req.put(None)
            proc.join(timeout=2.0)
        except Exception:
            pass
        if proc.is_alive():
            proc.terminate()
        self._sim_done_id = self._sim_job_id
        if self.status == STATUS_EXECUTING:
            self.status = STATUS_IDLE

    def simulate(self, stride=8, speed=1.0):
        """Simulate current trajectories (blocking wrapper around
        simulate_proc, keeps execute() working)."""
        self.simulate_proc(stride=stride, speed=speed)
        self.wait_sim_done()

    def simulate_thread(self, stride=8, speed=1.0):
        """Simulate current trajectories using viser."""

        import viser
        from viser.extras import ViserUrdf
        from yourdfpy import urdf
        import webbrowser, threading

        self.status = STATUS_PROCESSING

        def _viser_set_q(q):
            """Push a joint configuration to the viser scene."""
            q = np.concatenate([q, self._fixed_q])  # np.asarray(q, dtype=float)
            # assert len(q) == len(self.viser_joint_names), (
            #     "robot.q has %d joints, URDF has %d"
            #     % (len(q), len(self.viser_joint_names))
            # )
            self.viser_urdf.update_cfg(q)

        def _launch_viser(host="localhost", port=8080):
            """Start the viser server (once) and load the robot URDF."""
            if self.viser_server is not None:
                return
            server = viser.ViserServer(host=host, port=port)
            server.initial_camera.position = (1.5, 1.5, 1.5)
            server.scene.add_grid("grid")

            urdf_model = urdf.URDF.load(
                self.robot.urdf_file, load_meshes=True, build_scene_graph=True
            )

            # Takes a path (or a yourdfpy.URDF object, see note below)
            self.viser_urdf = ViserUrdf(
                server, urdf_or_path=urdf_model, load_meshes=True
            )
            self._fixed_q = np.array(urdf_model.cfg, dtype=float)[7:]
            # Actuated joint names, in the order expected by update_cfg()
            self.viser_joint_names = list(
                self.viser_urdf.get_actuated_joint_limits().keys()
            )

            self.viser_server = server
            _viser_set_q(self.robot.q)

            self.viser_pts = np.empty((0, 3))

            print("Viser viewer at http://%s:%d" % (host, port))

            port = self.viser_server.get_port()
            # 0.0.0.0 is not a valid browser address
            url_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
            url = "http://%s:%d" % (url_host, port)
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()

        _launch_viser()

        motions = self.get_motions_safe()
        self.status = STATUS_EXECUTING

        Qs = np.vstack([motion.Qs for motion in motions])
        pts = np.array([self.robot.pen_tcp_pos(q)[:3] for q in Qs][::10])

        if self.viser_pts.size == 0:
            self.viser_pts = pts
        else:
            self.viser_pts = np.vstack([self.viser_pts, pts])

        MAX_POINTS = 10000
        if len(self.viser_pts) > MAX_POINTS:
            self.viser_pts = self.viser_pts[-MAX_POINTS:]

        num_points = len(self.viser_pts)
        if num_points > 1:
            # Add the point cloud to the scene.
            colors = np.zeros((num_points, 3), dtype=np.uint8)
            dists = self.pad.dist(
                self.viser_pts
            )  # np.array([self.pad.dist(p) for p in self.viser_pts])
            dists = np.clip(dists / 0.01, 0.0, 1.0)
            # colors[:, 0] = 239
            # colors[:, 1] = 191
            # colors[:, 2] = 4
            colors[:, 0] = (239 * dists).astype(np.uint8)
            colors[:, 1] = (191 * dists).astype(np.uint8)
            colors[:, 2] = (4 * dists).astype(np.uint8)

            self.viser_server.scene.add_point_cloud(
                name="/trajectory_points",
                points=self.viser_pts,
                colors=colors,
                point_size=0.0008,
            )

            # segments = np.stack([self.viser_pts[:-1], self.viser_pts[1:]], axis=1)

            # colors = np.zeros_like(segments, dtype=np.uint8)
            # colors[:, :, :] = [0, 255, 255]

            # self.viser_server.scene.add_line_segments(
            #     name="/line_segments",
            #     points=segments,
            #     colors=colors,
            #     thickness=0.002,
            # )

        # q_old = self.robot.q
        for motion in motions:
            for q in motion.Qs[::stride]:
                # self.robot.q = q
                _viser_set_q(q)
                time.sleep(cfg.robot_dt / speed)
            _viser_set_q(motion.Qs[-1])
            # in case we skip smth with stride
        self.robot.q = motion.Qs[-1]

        self.status = STATUS_IDLE

    # def stop_viser(self):
    #     if self._viser_proc is not None:
    #         self._viser_req.put(None)
    #         self._viser_proc.join(timeout=2.0)
    #         if self._viser_proc.is_alive():
    #             self._viser_proc.terminate()
    #         self._viser_proc = None

    # def simulate(self):
    #     """Simulate current trajectories using Swift"""
    #     if self.swift_env is None:
    #         env = swift.Swift()
    #         env.launch(realtime=True)
    #         env.add(self.robot)
    #         self.swift_env = env
    #     else:
    #         env = self.swift_env

    #     t = time.time()
    #     q_old = self.robot.q
    #     i = 0
    #     # while i < len(self.Qs):
    #     #     self.robot.q = self.Qs[i]

    #     #     dt = time.time() - t
    #     #     env.step(cfg.robot_dt)
    #     #     i += max(1, int(dt/cfg.robot_dt))
    #     #     t = time.time()
    #     for motion in self.motions:
    #         for q in motion.Qs:
    #             self.robot.q = q
    #             env.step(cfg.robot_dt)

    #     # Reset robot after simulation
    #     # self.robot.q = q_old

    def delay(self, delay):
        if delay > 0:
            print("%f second delay" % delay)
            time.sleep(delay)

    def motion_gui(self, imgui):
        return self.editor.gui(imgui, self)

    def read_states(self):
        if self.panda is None:
            # self.robot.q = self.robot.qr
            print("No panda, can't read states")
            return

        self.robot.q = self.panda.get_robot().read_once().q  # panda.q
        self.grasped = self.gripper.read_once().is_grasped
        # print('Grasped:', self.grasped)

    def _move_to_motion_start(self, target):
        """Approach the first pose slowly; abort if the approach fails."""
        speed_factor = 0.05
        print("Moving to initial position; approach speed factor:", speed_factor,
              "target_q:", list(target), flush=True)
        try:
            result = self.panda.move_to_joint_position(target, speed_factor=speed_factor)
            if result is not None and not result:
                raise RuntimeError("Initial position move reported failure")
        except Exception:
            try:
                state = self.panda.get_state()
                fields = ("robot_mode", "current_errors", "last_motion_errors",
                          "q", "dq", "tau_ext_hat_filtered", "O_F_ext_hat_K",
                          "joint_collision", "cartesian_collision")
                print("Initial approach failed; robot state:",
                      {name: str(getattr(state, name, "unavailable")) for name in fields},
                      flush=True)
            except Exception as diagnostic_error:
                print("Could not read approach failure state:", diagnostic_error, flush=True)
            raise
        print("Initial position reached", flush=True)

    def _exec_joint_motion(self, motion):
        from panda_py import controllers

        Q = motion.Qs
        dQ = motion.dQs

        print("TILT_CHECK_V1:", os.path.abspath(__file__),
              "samples:", len(dQ), flush=True)
        diagnostic_samples = {int((len(dQ) - 1) * fraction)
                              for fraction in (.25, .5, .75)}
        joint_snapshots = []
        measured_q = []
        execution_status = "interrupted"

        self._move_to_motion_start(Q[0])
        self.delay(0.15)
        i = 0
        print("Starting control loop")
        ctrl = controllers.JointPosition()
        Kp = np.array([600, 600, 600, 600, 250, 150, 50])  # *1.3 #*0.5
        # Kp = np.array([600, 600, 600, 600, 250, 50, 50]) #*0.5
        # Kp = np.array([600, 600, 600, 600, 250, 20, 50]) #*0.5
        # Kp = np.array([1000.0, 1000.0, 1000.0, 1000.0, 500.0, 300.0, 100.0]) #*0.8

        Kv = 1.0 * 2.0 * np.sqrt(Kp)
        Kv[-1] = 10.0
        Kv[-2] = 20.0
        Kv[-3] = 20.0
        # print('Kv', Kv)
        # Seems to be more stable
        # Kv = 0.5*np.sqrt(2.0*Kp)
        Kv[-1] = 5.0

        print("Kp", Kp)
        print("Kv", Kv)
        ctrl.set_stiffness(Kp)
        ctrl.set_damping(Kv)
        panda = self.panda
        dq_thresh = 0.001
        dq0 = np.zeros(7)

        self.panda.enable_logging(len(Q) + 1000)
        try:
            panda.start_controller(ctrl)
            with panda.create_context(frequency=1000) as ctx:
                while ctx.ok():
                    if i < len(dQ):
                        measured_q.append(panda.get_state().q)
                        ctrl.set_control(Q[i], dQ[i])
                        if i in diagnostic_samples:
                            joint_snapshots.append((i, list(Q[i]),
                                                    list(panda.get_state().q)))
                        i += 1
                    else:
                        ctrl.set_control(Q[-1], dq0)
                        dq = panda.get_state().dq
                        if abs(np.max(dq)) < dq_thresh:
                            break
            execution_status = "completed"
        finally:
            try:
                print("Stopping controller")
                self.panda.stop_controller()
                self.panda.disable_logging()
            finally:
                for sample, planned, measured in joint_snapshots:
                    print("TILT_CHECK_Q:", {"sample": sample,
                          "total": len(dQ), "planned_q": planned,
                          "measured_q": measured}, flush=True)
                try:
                    from .execution_log import save_execution
                    save_execution(Q, dQ, measured_q, cfg.robot_dt, execution_status)
                except Exception as exc:
                    print("Could not save execution log:", exc)

    def handeye_image(self):
        img = Image.fromarray(self.handeye.cam_image)
        return img

    def _exec_drawing_motion(self, motion):
        from panda_py import controllers

        assert False
        Q = motion.Qs
        dQ = motion.dQs

        print("Moving to initial position")
        self.panda.move_to_joint_position(Q[0])

        self.delay(0.5)
        print("Starting Cartesian impedance control loop")
        ctrl = controllers.JointPosition()
        Kp = np.diag([800, 800, 150, 30, 30, 30])

        # NB pandapy uses the Eigen (memory) convention of putting w first in Quaternions
        def eigen_quat(q):
            return [q[1], q[2], q[3], q[0]]

        stiffness_orientation = self.pad.get_pen_orientation(
            self.robot, Q[0]
        )  # self.robot.q)
        ctrl = controllers.CartesianImpedance(
            impedance=Kp,
            filter_coeff=1.0,
            nullspace_stiffness=5.0,
            stiffness_orientation=eigen_quat(stiffness_orientation),
        )

        # Get trajectory in 'hand space'
        Pos = []
        Orn = []
        for q in Q:
            x = self.robot.hand_tcp_pos(q)
            Pos.append(x[:3])
            Orn.append(eigen_quat(x[3:]))

        n = len(Q)
        i = 0
        dq_thresh = 0.0001

        panda = self.panda
        panda.start_controller(ctrl)
        with panda.create_context(frequency=1000) as ctx:
            while ctx.ok():
                if i < n:
                    ctrl.set_control(Pos[i], Orn[i], Q[i])
                    i += 1
                else:
                    ctrl.set_control(Pos[-1], Orn[-1], Q[-1])
                    dq = panda.get_state().dq
                    i += 1
                    if abs(np.max(dq)) < dq_thresh and i > (n + 1000):
                        break
        print("Stopping Cartesian impedance controller")
        self.panda.stop_controller()

    def qdone_callback(self, data):
        self.robot.q = np.array(data.position)
        self.debug_q = np.array(data.position)
        self.server_busy = False
        self.response = data.name
        self._exec_done_evt.set()

    def execute(self, delay=0.2, force_drawing=False):
        """Execute the current joint motion"""
        self.status = STATUS_PROCESSING
        motions = self.get_motions_safe()
        try:
            if self.panda is not None:
                self.delay(delay)

                for motion in motions:
                    if motion.grasp is not None:
                        if motion.grasp == False:
                            self.ungrasp()
                        elif type(motion.grasp) == bool:
                            self.grasp()
                        else:
                            self.grasp(motion.grasp)
                        time.sleep(0.1)  # 1.0)

                    # Q = self.Qs
                    # dQ = self.dQs
                    self.status = STATUS_EXECUTING
                    if motion.is_drawing or force_drawing:
                        raise ValueError("Deprecated")
                        self._exec_drawing_motion(motion)
                    else:
                        self._exec_joint_motion(motion)

                return np.array(self.panda.q)
            elif self.has_ros():
                self.execute_proc()
                self.wait_exec_done()
                print("Finished motion")

                # for motion in motions:
                #     if motion.grasp is not None:
                #         if motion.grasp == False:
                #             with self.wait():
                #                 self.send_msg("exec:ungrasp")
                #         elif type(motion.grasp) == bool:
                #             with self.wait():
                #                 self.send_msg("exec:grasp")
                #             # self.grasp()
                #         else:
                #             print(
                #                 "Received grasping with parameters, not implemented yet"
                #             )
                #             with self.wait():
                #                 self.send_msg("exec:grasp")
                #             # self.grasp(motion.grasp)
                #         # time.sleep(0.3) #1.0)

                #     if len(motion.Qs):
                #         self.send_msg("exec:trajectory")
                #         with self.wait():
                #             self.send_joint_trajectory(motion.Qs, motion.dQs)
                #             self.status = STATUS_EXECUTING
                #         self.send_msg("exec:trajectory_done")
            else:
                print("No panda or ros, can't execute, simulating")
                self.simulate()
            print("Finished motion")
        except ValueError:
            print("Could not finish motion")
        self.status = STATUS_IDLE

    def goto_joint_position(self, q):
        if type(q) == str:
            name = q
            q = self.editor.get_position(name)
            if q is None:
                print("Invalid position name:", name)
                print(self.editor.positions)
                return
        print("goto ", q)
        if self.panda is not None:
            print("Actually moving the robot")
            self.panda.move_to_joint_position(np.array(q))
            print("Done moving")
        else:
            self.robot.q = q
            if state.has_ros:
                self.send_joint_pos(q)

    def grasp(
        self,
        mm=cfg.default_grasp_mm,
        speed=0.2,
        force=10.0,
        epsilon_inner_mm=0.04 * 1000,
        epsilon_outer_mm=0.04 * 1000,
    ):
        """Grasp with a width specified in mm"""
        if self.gripper is None:
            print("No gripper!")
            return
        print(
            "Graspingggg",
            mm / 1000,
            speed,
            force,
            epsilon_inner_mm / 1000,
            epsilon_outer_mm / 1000,
        )
        self.gripper.grasp(
            mm / 1000, speed, force, epsilon_inner_mm / 1000, epsilon_outer_mm / 1000
        )  # Might want to increase pressure current 10 N
        # self.gripper.grasp(mm/1000, 0.2, 10, 0.04, 0.04)

    def ungrasp(self):
        """Release the gripper"""
        if self.gripper is None:
            print("No gripper!")
            return
        self.gripper.stop()
        self.gripper.move(100.0 / 1000, 0.2)

    def go_aruco(self):
        self.update_handeye()
        if self.panda is None and state.has_ros:
            print("Waiting for movement")
            with self.wait():
                self.goto_joint_position("Aruco")
        else:
            self.goto_joint_position("Aruco")
        print("Updating handeye")
        self.update_handeye()
        print("Clearing aruco")
        self.clear_aruco()

    def plot_trajectory_stats(self, task_trajectories=[]):
        Qs = []
        dQs = []
        for motion in self.motions:
            Qs += motion.Qs
            dQs += motion.dQs

        if Qs:
            ilqr.plot_trajectory_stats(
                self.robot,
                Qs,
                dQs,
                trajectories=task_trajectories,
                filename=self.plot_path,
            )

    def clear_motions(self):
        self.motions = []
        self.trajectory_status = True

    def get_motions_safe(self):
        if not self.motions:
            print("Get motions: No motions to get")
            return []
        motions = []
        # Check if we need an approach from robot to initial cfg in motion
        Qs_cur, dQs_cur = self.get_planned_joint_trajectory()
        Qs, dQs = tu.joint_approach(self.robot.q, Qs_cur[0])
        if Qs:
            motions.append(Motion(Qs, dQs))
        return motions + self.motions

    def plan_joint_approach(self, q):
        """Plan a joint approach to a target position"""
        warnings.warn(
            "Consider to deprecate plan_joint_approach, use explicit initial cfg instead"
        )
        Qs, dQs = tu.joint_approach(self.robot.q, q)
        self.motions = [Motion(Qs, dQs)]
        self.trajectory_status = self.robot.check_joint_trajectory(Qs, dQs)
        if not self.trajectory_status or self.safe_mode:
            self.plot_trajectory_stats()

    def plan_joint_trajectory(self, Qs, dQs, plot=False, task_trajectories=[]):
        self.read_states()
        # PLOT the trajctory if
        self.trajectory_status = self.robot.check_joint_trajectory(Qs, dQs)
        print("Trajectory status", self.trajectory_status)
        print("Safe mode", self.safe_mode)

        self.motions = [Motion(Qs, dQs)]

        if not self.trajectory_status or self.safe_mode:
            print("Plotting")
            self.plot_trajectory_stats(task_trajectories)

        # utils.save_pkl([self.Qs, self.dQs], 'trajectory.pkl')
        # if plot:
        # self.plot_trajectory_stats(task_trajectories)
        # ilqr.plot_trajectory_stats(self.robot,
        #                             self.Qs,
        #                             self.dQs,
        #                             trajectories=task_trajectories,
        #                             filename=self.plot_path)

    def plan_pad_trajectories(self, trajectories, rest=0.0):
        trajectories = self.pad.augment_with_pen_orientation(
            trajectories, self.robot, self.robot.qr
        )
        self.plan_task_trajectories(trajectories, rest)

    def compute_task_trajectories(
        self,
        trajectories,
        rest=0.0,
        q=None,
        stiff_orn=False,
        script_motion=False,
        tip_frame="tiba_pen_tcp",
        orientation_stiffness=None,
        free_roll=False,
    ):
        """Plan trajectories for the robot given in task space as
        a sequence of position and quaternion rotation poses [x, y, z, q_0, q_1, q_2, q_3].
        The trajectory is assumed to be sampled at a frequency of (1.0 / cfg.dt) Hz.
        The result is a joint trajectory sampled at (1.0 / cfg.robot_dt) Hz

        orientation_stiffness: if given (and stiff_orn is False), the orientation
            weight for this call instead of drawing/script_orientation_stiffness.
        free_roll: ignore rotation about the pen axis (round pen); the pen's
            direction is still tracked. See ilqr.free_roll_weights.
        """

        if q is None:
            q = self.robot.q

        precisions = np.ones(6)
        if not stiff_orn:
            if orientation_stiffness is not None:
                precisions[3:] *= orientation_stiffness
            elif not script_motion:
                precisions[3:] *= self.drawing_orientation_stiffness
            else:
                precisions[3:] *= self.script_orientation_stiffness
        planner = ilqr.iLQRPlannerVelocity(
            self.robot.urdf_file,
            q,
            subsample=int(cfg.dt / cfg.robot_dt),
            tip_frame=tip_frame,
        )
        #
        Qs, dQs, linked_trajectories = planner.plan(
            trajectories,
            rest=rest,
            limits=self.robot.limits,  # panda_limits,
            weights=precisions,
            get_trajectories=True,
            r=cfg.ilqr_r,
            free_roll=free_roll,
        )
        self.last_plan_diagnostic_segments = planner.diagnostic_segments

        self.trajectory_status = self.robot.check_cartesian_trajectories(
            linked_trajectories
        )
        if not self.trajectory_status:
            print("Warning in computed cartesian trajectories")
            plot_cartesian_trajectories(linked_trajectories)
            return Qs, dQs
        # planner = ilqr.iLQRPlannerAcceleration(self.robot.urdf_file,
        #                                        q,
        #                                        subsample=int(cfg.dt/cfg.robot_dt),
        #                                        tip_frame=tip_frame
        #                                        )
        # Qs, dQs, linked_trajectories = planner.plan(trajectories, rest=rest, limits=robot.panda_limits, qd_lim=self.robot.qd_lim, get_trajectories=True)

        # plot_cartesian_trajectories(linked_trajectories)
        return Qs, dQs

    def plan_task_trajectories(
        self, trajectories, rest=0.0, q=None, tip_frame="tiba_pen_tcp"
    ):
        Qs, dQs = self.compute_task_trajectories(trajectories, rest, q, tip_frame)
        self.plan_joint_trajectory(Qs, dQs, trajectories)

    def plan_and_execute_script(self, path, **kwargs):
        if "Pick" in path and self.grasped:
            print("Cannot execute grip motion")
            return
        self.plan_script(path, **kwargs)
        if self.trajectory_status:
            self.execute()

    def plan_script_key_name(self, key, append_to_configuration=None):
        """Plan a script with a name from the motions.yaml file
        `append_to_configuration` is an optional joint state. If specified,
        current motions will not be cleared
        """
        if not key in self.scripts:
            print("Script does not exist")
            print(self.scripts.keys())
            return
        script = self.scripts[key]
        args = script["args"] if "args" in script else {}

        self.plan_script(
            script["file"], append_to_configuration=append_to_configuration, **args
        )

    def plan_script(self, path, append_to_configuration=None, **kwargs):
        """Plan a script with a given path"""
        self.reload_scripts()

        if path in self.scripts:
            return self.plan_script_key_name(path, append_to_configuration)

        # Local functions
        import numpy as np

        path = os.path.join(self.base_path, path)

        # Local state to incrementally build trajectory
        state = lambda: None
        if append_to_configuration is not None:
            state.q = append_to_configuration
        else:
            state.q = self.robot.q
        state.pose = self.robot.pen_tcp_pose(state.q)
        state.hand_pose = self.robot.hand_tcp_pose(state.q)

        # Clear joint trajectory or append a new one
        if append_to_configuration is None:
            self.motions = [Motion([], [])]
        else:
            self.motions.append(Motion([], []))

        # self.Qs = []
        # self.dQs = []
        print("Script arguments:")
        print(kwargs)
        # local variable context for script (updated later)
        var_context = {}

        def require_args(*args):
            missing = []
            for arg in args:
                if arg not in kwargs:
                    missing.append(arg)
            if missing:
                raise (ValueError("Missing arguments: " + ", ".join(missing)))

        def update_state(q):
            state.q = q
            state.pose = self.robot.pen_tcp_pose(state.q)
            state.hand_pose = self.robot.hand_tcp_pose(state.q)
            # print('Updated pose to', state.pose)

        def joint_move(q):
            if type(q) == str:
                name = q
                q = self.editor.get_position(name)
                if q is None:
                    print(self.editor.positions)
                    raise ValueError("Position does not exist")
            Q, dQ = tu.joint_approach(state.q, q)
            # print(Q)
            # print(dQ)
            if len(Q):
                self.motions[-1].Qs += list(Q)
                self.motions[-1].dQs += list(dQ)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def tool_align(y):
            dest_pose = tu.align_pose_zy(state.pose, [0, 0, -1], [-1, 0, 0])
            trajectories = [tu.approach_sequence([state.pose, dest_pose])]
            Qs, dQs = self.compute_task_trajectories(
                trajectories, q=state.q, script_motion=True
            )
            if len(Qs):
                self.motions[-1].Qs += list(Qs)
                self.motions[-1].dQs += list(dQs)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def tool_align_dip():
            tool_align([-1, 0, 0])

        def hand_align(y):
            dest_pose = self.robot.get_pos(state.q, "tiba_hand_tcp")
            dest_pose = tu.align_pose_zy(dest_pose, [0, 0, -1], y)
            # dest_pose = self.robot.hand_frame_to_pen_tcp(dest_pose)
            trajectories = [tu.approach_sequence([state.hand_pose, dest_pose])]
            Qs, dQs = self.compute_task_trajectories(
                trajectories, q=state.q, tip_frame="tiba_hand_tcp", script_motion=True
            )
            if len(Qs):
                self.motions[-1].Qs += list(Qs)
                self.motions[-1].dQs += list(dQs)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def hand_align_pick_tool():
            hand_align([0, -1, 0])

        def move_xyz(v):
            # print(state.pose)
            dest_pose = np.array(state.pose)
            dest_pose[:3, 3] += v
            # print(dest_pose)
            trajectories = [tu.approach_sequence([state.pose, dest_pose])]
            Qs, dQs = self.compute_task_trajectories(
                trajectories, q=state.q, script_motion=True
            )
            if len(Qs):
                self.motions[-1].Qs += list(Qs)
                self.motions[-1].dQs += list(dQs)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def goto_xyz_hand(pos):
            # print(state.pose)
            dest_pose = np.array(state.hand_pose)
            dest_pose[:3, 3] = pos
            trajectories = [tu.approach_sequence([state.hand_pose, dest_pose])]
            Qs, dQs = self.compute_task_trajectories(
                trajectories, q=state.q, tip_frame="tiba_hand_tcp", script_motion=True
            )
            if len(Qs):
                self.motions[-1].Qs += list(Qs)
                self.motions[-1].dQs += list(dQs)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def goto_xyz(pos):
            # print(state.pose)
            dest_pose = np.array(state.pose)
            dest_pose[:3, 3] = pos
            # print(dest_pose)
            trajectories = [tu.approach_sequence([state.pose, dest_pose])]
            Qs, dQs = self.compute_task_trajectories(
                trajectories, q=state.q, script_motion=True
            )
            if len(Qs):
                self.motions[-1].Qs += list(Qs)
                self.motions[-1].dQs += list(dQs)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def xy_circles(radius_mm, rep):
            p0 = state.pose.t
            pts = []
            n = 800  # NB that for planar movements TOPP breaks
            radius = radius_mm / 1000
            for i in range(rep):
                for a in np.linspace(0, 2 * np.pi, n)[:-1]:
                    pts.append(p0 + np.array([np.cos(a), np.sin(a), 0]) * radius)
            # pts.append(p0)
            to_plan = [np.array([p0, pts[0]]), np.array(pts), np.array([pts[-1], p0])]
            paths, _, _ = tu.plan_polylines_time_optimal(
                to_plan,
                max_speed=cfg.cartesian_speed,
                accel_time=cfg.acceleration_time,
                tol=0.01,
            )
            orn = tu.to_pos_orn(state.pose)[3:]
            trajectories = [[np.concatenate([p, orn]) for p in P] for P in paths]
            Qs, dQs = self.compute_task_trajectories(
                trajectories, q=state.q, script_motion=True
            )
            if len(Qs):
                self.motions[-1].Qs += list(Qs)
                self.motions[-1].dQs += list(dQs)
                update_state(self.motions[-1].Qs[-1])
            else:
                print("Empty trajectory")

        def grasp(mm=cfg.default_grasp_mm):
            self.motions.append(Motion([], [], grasp=mm))

        def ungrasp():
            self.motions.append(Motion([], [], grasp=False))

        print("Compiling script")
        # update varaibles for script
        var_context.update(locals())
        var_context.update(kwargs)
        # Try compiling and executing
        try:
            prog_text = open(path).read()
            prog = compile(prog_text, path, "exec")
            exec(prog, var_context)
            # Success, view joint trjectory
        except Exception as e:
            print("Error in script: " + path)
            print(e)
            traceback.print_exc()

        Qs, dQs = self.get_planned_joint_trajectory(self.get_motions_safe())
        self.trajectory_status = self.robot.check_joint_trajectory(Qs, dQs)
        if append_to_configuration is None:
            if not self.trajectory_status or self.safe_mode:
                print(
                    "Plotting with safe mode:",
                    self.safe_mode,
                    "status:",
                    self.trajectory_status,
                )
                self.plot_trajectory_stats()


def plot_cartesian_trajectories(trajectories):
    ply.figure(title="Cartesian trajectory")

    Tv = 0.0
    Ta = 0.0
    trajectories = [np.array(P) for P in trajectories]

    for i, X in enumerate(trajectories):
        velocity = np.diff(X, axis=0) / cfg.dt
        acceleration = np.diff(velocity, axis=0) / cfg.dt
        if not len(acceleration):
            continue
        # speed = velocities[i] #tu.compute_speed(X, cfg.dt)
        # accel = accelerations[i] #tu.compute_accel(X, cfg.dt)
        tv = np.linspace(0, (len(velocity)) * cfg.dt, len(velocity)) + Tv
        ta = np.linspace(0, (len(acceleration)) * cfg.dt, len(acceleration)) + Ta
        ply.subplot(1, 1, title="Velocity")
        ply.plot(tv, velocity[:, 0], color=ply.categorical_color(i))
        ply.plot(tv, velocity[:, 1], color=ply.categorical_color(i))
        ply.plot(tv, velocity[:, 2], color="b", alpha=0.5)
        ply.subplot(1, 2, title="Acceleration")
        ply.plot(ta, acceleration[:, 0], color=ply.categorical_color(i))
        ply.plot(ta, acceleration[:, 1], color=ply.categorical_color(i))
        ply.plot(ta, acceleration[:, 2], color="b", alpha=0.5)

        Tv = tv[-1] + cfg.dt
        Ta = ta[-1] + cfg.dt

    ply.subplot(2, 1, title="Trajectory 2d")
    ply.stroke(trajectories, "k")
    ply.axis_equal(True)

    ply.subplot(2, 2, title="Trajectory 3d")
    for X in trajectories:
        ply.stroke3d(X)
    ply.show()


def _viser_sim_worker(req_q, resp_q, urdf_file, host="localhost", port=8080):
    """Persistent worker process that owns the viser session.
    Waits for job dicts on `req_q`, posts ("done", job_id) on `resp_q`:
      {"cmd": "sim", "job_id", "motions", "points", "colors", "stride", "speed", "dt"}
      {"cmd": "q", "q": joints}                # set current configuration
      {"cmd": "urdf", "urdf_file": path}       # e.g. after a tool change
    A `None` message terminates the worker.
    """
    import viser
    from viser.extras import ViserUrdf
    from yourdfpy import urdf
    import webbrowser, threading

    print("Viser worker process started (pid %d)" % os.getpid())
    server = viser.ViserServer(host=host, port=port)
    server.initial_camera.position = (1.5, 1.5, 1.5)
    server.scene.add_grid("grid")

    def load_urdf(path):
        model = urdf.URDF.load(path, load_meshes=True, build_scene_graph=True)
        return model, ViserUrdf(server, urdf_or_path=model, load_meshes=True)

    urdf_model, viser_urdf = load_urdf(urdf_file)
    fixed_q = np.array(urdf_model.cfg, dtype=float)[7:]

    def set_q(q):
        viser_urdf.update_cfg(np.concatenate([np.asarray(q, dtype=float), fixed_q]))

    url_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    url = "http://%s:%d" % (url_host, server.get_port())
    print("Viser viewer at", url)
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    resp_q.put(("ready", None))

    while True:
        msg = req_q.get()
        if msg is None:
            break
        try:
            cmd = msg.get("cmd")
            if cmd == "sim":
                job_id = msg["job_id"]
                points, colors = msg["points"], msg["colors"]
                stride = max(1, int(msg["stride"]))
                speed = float(msg["speed"])
                if speed <= 0.0:
                    speed = 1.0
                dt = float(msg["dt"])
                if points is not None and len(points) > 1:
                    server.scene.add_point_cloud(
                        name="/trajectory_points",
                        points=points,
                        colors=colors,
                        point_size=0.0008,
                    )
                for Qs in msg["motions"]:
                    for q in Qs[::stride]:
                        set_q(q)
                        time.sleep(dt / speed)
                    if len(Qs):
                        set_q(Qs[-1])
                resp_q.put(("done", job_id))
            elif cmd == "q":
                set_q(msg["q"])
            elif cmd == "urdf":
                try:
                    viser_urdf.remove()
                except Exception:
                    pass
                urdf_model, viser_urdf = load_urdf(msg["urdf_file"])
                fixed_q = np.array(urdf_model.cfg, dtype=float)[7:]
        except Exception:
            print("Exception in viser worker:")
            traceback.print_exc()
            if isinstance(msg, dict) and "job_id" in msg:
                resp_q.put(("done", msg["job_id"]))  # don't wait forever

    print("Viser worker exiting")


def _ros_exec_thread(iface, motions, timeout):
    """Background executor for the ros path: publishes each motion, then
    sleeps on an event until /tiba/qdone arrives. All waiting is event-based
    (GIL released), so this does not compete with IK planning in the main
    thread - unlike a viser animation loop, which is why the sim worker is a
    process but this is only a thread."""

    def check_resp():
        resp = iface.response
        if not isinstance(resp, str):  # JointState.name is string[]
            resp = "".join(resp)
        return resp.lower() != "error"

    error = False
    try:
        for m in motions:
            if iface._exec_stop:
                break
            if m["grasp"] is not None:
                iface._exec_done_evt.clear()
                iface.send_msg("exec:ungrasp" if m["grasp"] is False else "exec:grasp")
                woke = iface._exec_done_evt.wait(timeout)
                if iface._exec_stop:
                    break
                if not woke or not check_resp():
                    if not woke:
                        print("ROS exec thread: grasp timed out after %.1f s; "
                              "no /tiba/qdone response" % timeout)
                    else:
                        print("ROS exec thread: grasp rejected by server; "
                              "response=%r. Check tiba_server logs." % (iface.response,))
                    error = True
                    break
            Qs, dQs = m["Qs"], m["dQs"]
            if len(Qs):
                iface.send_msg("exec:trajectory")
                iface._exec_done_evt.clear()
                iface.send_joint_trajectory(Qs, dQs, check=False)
                woke = iface._exec_done_evt.wait(timeout)
                if iface._exec_stop:
                    break
                if not woke or not check_resp():
                    if not woke:
                        print("ROS exec thread: trajectory timed out after %.1f s "
                              "(%d samples); no /tiba/qdone response. "
                              "Check tiba_server logs and ROS connection."
                              % (timeout, len(Qs)))
                    else:
                        print("ROS exec thread: trajectory rejected by server; "
                              "response=%r. Check tiba_server logs for the "
                              "controller error." % (iface.response,))
                    error = True
                    break
                iface.send_msg("exec:trajectory_done")
    except Exception:
        print("Exception in ROS exec thread:")
        traceback.print_exc()
        error = True
    iface._exec_error = error
    print("Could not finish motion" if error else "Finished motion")
