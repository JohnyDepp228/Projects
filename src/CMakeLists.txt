cmake_minimum_required(VERSION 3.14)
project(CNN CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    add_compile_options(-finput-charset=UTF-8 -fexec-charset=UTF-8)
endif()

add_executable(CNN  ./main.cpp
                    ./filters.cpp
                    ./maps.cpp
                    ./channelmap.cpp
                    ./channel.cpp
                    ./classifierlayer.cpp
                    ./classifierweight.cpp
                    ./classifier.cpp
                    ./cnn.cpp
                    ./config.cpp
                    ./image.cpp
                    ./readandshuffle.cpp
                    ./stb_impl.cpp
              )



