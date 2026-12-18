# HISPARK_ARM_TOOLCHAIN_PATH points to the toolchain root, not its bin directory.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(arm_bin "$ENV{HISPARK_ARM_TOOLCHAIN_PATH}/bin")
if(NOT IS_DIRECTORY "${arm_bin}")
    message(FATAL_ERROR "HISPARK_ARM_TOOLCHAIN_PATH must contain a bin directory")
endif()
find_program(CMAKE_C_COMPILER NAMES arm-linux-musleabi-gcc arm-linux-gnueabihf-gcc
            PATHS "${arm_bin}" NO_DEFAULT_PATH)
find_program(CMAKE_CXX_COMPILER NAMES arm-linux-musleabi-g++ arm-linux-gnueabihf-g++
            PATHS "${arm_bin}" NO_DEFAULT_PATH)
if(NOT CMAKE_C_COMPILER OR NOT CMAKE_CXX_COMPILER)
    message(FATAL_ERROR "ARM GCC and G++ are required under ${arm_bin}")
endif()
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
