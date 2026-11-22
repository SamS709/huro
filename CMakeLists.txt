cmake_minimum_required(VERSION 3.8)
project(huro)

if(POLICY CMP0072)
  cmake_policy(SET CMP0072 NEW)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ROS2 Dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# Unitree ROS2 messages
find_package(unitree_go REQUIRED)
find_package(unitree_hg REQUIRED)
find_package(unitree_api REQUIRED)

# MuJoCo
find_package(mujoco REQUIRED)
find_package(glfw3 QUIET)
find_package(Threads REQUIRED)
if(TARGET glfw)
  set(SIM_GO2_GLFW_TARGET glfw)
elseif(TARGET glfw3)
  set(SIM_GO2_GLFW_TARGET glfw3)
else()
  find_library(SIM_GO2_GLFW_LIBRARY NAMES glfw glfw3)
  if(NOT SIM_GO2_GLFW_LIBRARY)
    message(FATAL_ERROR "GLFW library not found. Install libglfw3-dev.")
  endif()
  set(SIM_GO2_GLFW_TARGET "${SIM_GO2_GLFW_LIBRARY}")
endif()

set(
  DEPENDENCY_LIST
  unitree_go
  unitree_hg
  unitree_api
  rclcpp
  std_msgs
  sensor_msgs
  tf2
  tf2_ros
  rosbag2_cpp
)

set(
  SRCS
  src/motor_crc_hg.cc
)

set(SIMULATE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mujoco_simulate)
set(SIMULATE_SRCS
  ${SIMULATE_DIR}/simulate.cc
  ${SIMULATE_DIR}/glfw_adapter.cc
  ${SIMULATE_DIR}/glfw_dispatch.cc
  ${SIMULATE_DIR}/platform_ui_adapter.cc
  ${SIMULATE_DIR}/lodepng/lodepng.cpp
)

## TODO: Create a huro library and link it to the executables
# (thus removing the need to target_link_libraries() for all apps

## Compile Cpp Executables ##
add_executable(root_g1 apps/root_g1.cc ${SRCS})
target_include_directories(root_g1 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(root_g1 mujoco)
ament_target_dependencies(root_g1 ${DEPENDENCY_LIST})
target_compile_options(root_g1 PUBLIC "-Wall;-Wextra;-O3;")
target_compile_features(root_g1 PUBLIC c_std_99 cxx_std_17)
install(
  TARGETS root_g1
  DESTINATION lib/${PROJECT_NAME}
)

add_executable(root_go2 apps/root_go2.cc ${SRCS})
target_include_directories(root_go2 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(root_go2 mujoco)
ament_target_dependencies(root_go2 ${DEPENDENCY_LIST})
target_compile_options(root_go2 PUBLIC "-Wall;-Wextra;-O3;")
target_compile_features(root_go2 PUBLIC c_std_99 cxx_std_17)
install(
  TARGETS root_go2
  DESTINATION lib/${PROJECT_NAME}
)

add_executable(sim_g1 apps/sim_g1.cc ${SRCS})
target_include_directories(sim_g1 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  ${SIMULATE_DIR}
  ${SIMULATE_DIR}/lodepng)
target_sources(sim_g1 PRIVATE ${SIMULATE_SRCS})
target_link_libraries(sim_g1 mujoco ${SIM_GO2_GLFW_TARGET} Threads::Threads)
ament_target_dependencies(sim_g1 ${DEPENDENCY_LIST})
target_compile_features(sim_g1 PUBLIC c_std_99 cxx_std_17)
target_compile_options(sim_g1 PUBLIC "-Wall;-Wextra;-O3")
install(
  TARGETS sim_g1
  DESTINATION lib/${PROJECT_NAME}
)

add_executable(sim_go2 apps/sim_go2.cc ${SRCS})
target_sources(sim_go2 PRIVATE ${SIMULATE_SRCS})
target_include_directories(sim_go2 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
  ${SIMULATE_DIR}
  ${SIMULATE_DIR}/lodepng)
target_link_libraries(sim_go2 mujoco ${SIM_GO2_GLFW_TARGET} Threads::Threads)
ament_target_dependencies(sim_go2 ${DEPENDENCY_LIST})
target_compile_features(sim_go2 PUBLIC c_std_99 cxx_std_17)
target_compile_options(sim_go2 PUBLIC "-Wall;-Wextra;-O3")
install(
  TARGETS sim_go2
  DESTINATION lib/${PROJECT_NAME}
)

add_executable(g1_low_level apps/examples/g1_low_level.cc ${SRCS})
target_include_directories(g1_low_level PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(g1_low_level mujoco)
ament_target_dependencies(g1_low_level ${DEPENDENCY_LIST})
target_compile_options(g1_low_level PUBLIC "-Wall;-Wextra;-O3;")
target_compile_features(g1_low_level PUBLIC c_std_99 cxx_std_17)
install(
  TARGETS g1_low_level
  DESTINATION lib/${PROJECT_NAME}
)
## Install Python Executables ##
# Install Python modules
ament_python_install_package(${PROJECT_NAME}_py)
# Install Python executables
install(
  PROGRAMS apps/examples/g1_example.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/examples/go2_example.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/spacemouse_publisher.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/deploy_rl/g1.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  PROGRAMS apps/rl_tasks/locomotion/go2/go2_publisher_cnn.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/rl_tasks/locomotion/g1/g1_publisher.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/gz_base_tf_publisher.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/gz_go2_state_adapter.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/print_local_costmap_torch.py
  DESTINATION lib/${PROJECT_NAME}
)
install(
  PROGRAMS apps/go2_controller_test.py
  DESTINATION lib/${PROJECT_NAME}
)

## Generate Custom Message Types ##
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/SpaceMouseState.msg"
  DEPENDENCIES geometry_msgs
)

## Install Resources Folder ##
install(
  DIRECTORY resources
  DESTINATION share/${PROJECT_NAME}
)

## Install Launch Files ##
install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
