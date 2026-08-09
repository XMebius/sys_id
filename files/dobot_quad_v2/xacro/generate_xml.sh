#!/bin/sh


ros2 run xacro xacro dobot_quad.xacro>dobot_quad.urdf
cp dobot_quad.urdf ../urdf/
../../../../../third_party/mujoco/bin/compile dobot_quad.urdf dobot_quad.xml
#../../../../../third_party/mujoco/bin/compile mini_quad.urdf mini_quad.xml

