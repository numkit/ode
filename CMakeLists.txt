cmake_minimum_required(VERSION 3.20)
project(numkit_ode VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(FetchContent)

if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET stem::ode)
    find_package(stem_ode QUIET CONFIG)
    if(TARGET stem::stem_ode AND NOT TARGET stem::ode)
        add_library(stem::ode ALIAS stem::stem_ode)
    endif()
endif()
if(NOT TARGET stem::ode)
    set(STEM_ODE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/ode/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_ODE)
        set(FETCHCONTENT_SOURCE_DIR_STEM_ODE "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/ode" CACHE PATH "Local stem_ode checkout")
    endif()
    FetchContent_Declare(
        stem_ode
        GIT_REPOSITORY https://github.com/stemcpp/ode.git
        GIT_TAG        11d20aa899bd3609061c84a6b0ef843daa2618e7
    )
    FetchContent_MakeAvailable(stem_ode)
endif()

add_library(numkit_ode STATIC
    src/options.cpp
    src/ode23.cpp
    src/ode45.cpp
)
add_library(numkit::ode ALIAS numkit_ode)

target_include_directories(numkit_ode
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_ode PUBLIC numkit_value stem::ode)

if(MSVC)
    target_compile_options(numkit_ode PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_ode PRIVATE -Wall -Wextra -fPIC)
endif()
