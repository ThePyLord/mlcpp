cmake_minimum_required(VERSION 3.10)
project(mlcpp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

find_package(OpenCV REQUIRED)
find_package(PythonLibs REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

include_directories(${PYTHON_INCLUDE_DIRS})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(tests)

# Set output directories for different configurations
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/Debug)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/Release)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/Debug)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/Release)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/Debug)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/Release)

file(GLOB_RECURSE SOURCES RELATIVE ${CMAKE_SOURCE_DIR} "src/*.cpp")
add_executable(mlcpp main.cpp ${SOURCES})
target_include_directories(mlcpp PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(mlcpp ${OpenCV_LIBS} ${PYTHON_LIBRARIES})

# Set different compiler flags for Debug/Release
target_compile_options(mlcpp PRIVATE
  $<$<CONFIG:Debug>:-g -O0>
  $<$<CONFIG:Release>:-O3 -DNDEBUG>
)

# Define the test executables
add_executable(testMatrix tests/testMatrix.cpp ${SOURCES})
target_include_directories(testMatrix PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(testMatrix ${OpenCV_LIBS} ${PYTHON_LIBRARIES})

add_executable(testTensor tests/testTensor.cpp ${SOURCES})
target_include_directories(testTensor PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(testTensor ${OpenCV_LIBS} ${PYTHON_LIBRARIES})

# Add tests with correct paths
enable_testing()
# add_test(NAME MatrixTests COMMAND $<TARGET_FILE:testMatrix>)
add_test(NAME TensorTests COMMAND $<TARGET_FILE:testTensor>)