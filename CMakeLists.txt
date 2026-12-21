cmake_minimum_required(VERSION 3.8)
project(hex_ros_policy_client)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(pybind11_vendor REQUIRED)
find_package(pybind11 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(hex_ros_msgs REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY launch/ros2/
  DESTINATION share/${PROJECT_NAME}/launch/ros2)
install(DIRECTORY config/ros2/
  DESTINATION share/${PROJECT_NAME}/config/ros2)
install(FILES README.md README_cn.md
  DESTINATION share/${PROJECT_NAME})

install(PROGRAMS
  scripts/dual_manip_policy_bringup
  DESTINATION lib/${PROJECT_NAME})

pybind11_add_module(arm_topic_bridge
  src/arm_topic_bridge.cpp)
target_include_directories(arm_topic_bridge PRIVATE include)
target_link_libraries(arm_topic_bridge PRIVATE
  rclcpp::rclcpp
  ${hex_ros_msgs_TARGETS})
target_compile_options(arm_topic_bridge PRIVATE -Wall -Wextra)

install(TARGETS arm_topic_bridge
  DESTINATION ${PYTHON_INSTALL_DIR}/${PROJECT_NAME})

ament_package()
