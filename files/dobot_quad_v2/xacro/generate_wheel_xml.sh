#!/bin/sh


ros2 run xacro xacro dobot_quad_wheel.xacro>dobot_quad_wheel.urdf
cp dobot_quad_wheel.urdf ../urdf/
../../../../../third_party/mujoco/bin/compile dobot_quad_wheel.urdf dobot_quad_wheel.xml
#check_urdf mini_hex.urdf
#../../../../../third_party/mujoco/bin/compile mini_quad.urdf mini_quad.xml

