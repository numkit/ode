cmake_minimum_required(VERSION 3.20)
project(numkit_ode VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_ODE_BUILD_TESTS "Build numkit_ode C++ unit tests" ON)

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

if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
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
        GIT_TAG        acfa00a477263e7a26fdb7e17daf1edcb43847f6
    )
    FetchContent_MakeAvailable(stem_ode)
endif()

add_library(numkit_ode STATIC
    src/options.cpp
    src/solvers.cpp
    src/embedded_ode45.cpp
    src/embedded_ode23.cpp
    src/embedded_ode23s.cpp
    src/embedded_dde23.cpp
    src/embedded_ode15i.cpp
    src/embedded_bvp4c.cpp
    src/module.cpp
)
add_library(numkit::ode ALIAS numkit_ode)

target_compile_definitions(numkit_ode PUBLIC NUMKIT_ODE_STATIC=1)

target_include_directories(numkit_ode
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_ode
    PUBLIC  numkit_value stem::ode
    PRIVATE numkit_sys
)

if(MSVC)
    target_compile_options(numkit_ode PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_ode PRIVATE -Wall -Wextra -fPIC)
endif()

if(NUMKIT_ODE_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_ode_test tests/cpp_api_test.cpp)
    target_link_libraries(numkit_ode_test PRIVATE numkit_ode numkit_sys GTest::gtest_main)
    if(MSVC)
        target_compile_options(numkit_ode_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_ode_test COMMAND numkit_ode_test)
endif()
