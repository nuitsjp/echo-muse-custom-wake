cmake_minimum_required(VERSION 3.22.1)
project(custom_wake_trainer LANGUAGES CXX)

add_library(custom_wake_trainer SHARED wake_trainer_jni.cpp)
target_compile_features(custom_wake_trainer PRIVATE cxx_std_17)

if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(custom_wake_trainer PRIVATE -O3 -ffast-math -mfpu=neon-vfpv4 -marm -fno-exceptions -fno-rtti -fvisibility=hidden)
else()
    target_compile_options(custom_wake_trainer PRIVATE -O3 -ffast-math -fno-exceptions -fno-rtti -fvisibility=hidden)
endif()

target_link_options(custom_wake_trainer PRIVATE -Wl,--gc-sections -Wl,-z,max-page-size=16384)
target_link_libraries(custom_wake_trainer log m)
