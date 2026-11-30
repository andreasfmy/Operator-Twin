#!/bin/bash
# Abre Isaac Sim sin el entorno de ROS del sistema (Humble usa Python 3.10)
unset PYTHONPATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH
unset ROS_VERSION ROS_PYTHON_VERSION

# CUDA del sistema = 12.1, demasiado antigua para el PyTorch de Isaac.
# Se antepone la libcudart que trae Isaac para que tenga prioridad.
CUDART_DIR=$HOME/isaacsim/exts/isaacsim.pip.nv/pip_prebundle/nvidia/cuda_runtime/lib
# Bibliotecas internas de ROS 2 Humble que trae Isaac
ROS_LIB_DIR=$HOME/isaacsim/exts/isaacsim.ros2.core/humble/lib

export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=$CUDART_DIR:$ROS_LIB_DIR
exec $HOME/isaacsim/isaac-sim.sh "$@"
