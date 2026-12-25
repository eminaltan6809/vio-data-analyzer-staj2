cmake_minimum_required(VERSION 3.16)
project(plotjuggler_telemetry_grid VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(Qt6 REQUIRED COMPONENTS Core Widgets)

# Point PLOTJUGGLER_SDK_DIR to your PlotJuggler 4 SDK / include directory when building
set(PLOTJUGGLER_SDK_DIR "" CACHE PATH "Path to PlotJuggler 4 SDK headers")

add_library(toolbox_telemetry_grid_plugin SHARED
    telemetry_grid_toolbox.hpp
    telemetry_grid_toolbox.cpp
)

target_link_libraries(toolbox_telemetry_grid_plugin PRIVATE
    Qt6::Core
    Qt6::Widgets
)

if(PLOTJUGGLER_SDK_DIR)
    target_include_directories(toolbox_telemetry_grid_plugin PRIVATE "${PLOTJUGGLER_SDK_DIR}/include")
    if(EXISTS "${PLOTJUGGLER_SDK_DIR}/include/PlotJuggler/toolbox_base.h")
        target_compile_definitions(toolbox_telemetry_grid_plugin PRIVATE HAS_PLOTJUGGLER_SDK=1)
    endif()
endif()

set_target_properties(toolbox_telemetry_grid_plugin PROPERTIES
    PREFIX ""
)
