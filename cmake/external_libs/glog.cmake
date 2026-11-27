if(BUILD_LITE)
    if(MSVC)
        set(glog_CXXFLAGS "${CMAKE_CXX_FLAGS} -Dgoogle=mindspore_private")
        set(glog_CFLAGS "${CMAKE_C_FLAGS}")
        set(glog_LDFLAGS "${CMAKE_SHARED_LINKER_FLAGS}")
        if(DEBUG_MODE)
            set(glog_Debug ON)
        endif()
    else()
        set(glog_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2 ${SECURE_CXX_FLAGS} -Dgoogle=mindspore_private")
        set(glog_CFLAGS "-D_FORTIFY_SOURCE=2 -O2 ${SECURE_C_FLAGS}")
        set(glog_LDFLAGS "${SECURE_SHARED_LINKER_FLAGS}")
    endif()
    set(glog_patch ${TOP_DIR}/third_party/patch/glog/glog.patch001)
    set(glog_lib mindspore_glog)
else()
    if(MSVC)
        # add "/EHsc", for vs2019 warning C4530 about glog
        set(glog_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2 ${SECURE_CXX_FLAGS} -Dgoogle=mindspore_private /EHsc")
        if(DEBUG_MODE)
            set(glog_Debug ON)
        endif()
    else()
        set(glog_CXXFLAGS "-D_FORTIFY_SOURCE=2 -O2 ${SECURE_CXX_FLAGS} -Dgoogle=mindspore_private")
    endif()
    set(glog_CFLAGS "-D_FORTIFY_SOURCE=2 -O2")
    set(glog_patch ${CMAKE_SOURCE_DIR}/third_party/patch/glog/glog.patch001)
    set(glog_lib mindspore_glog)
endif()

if(NOT ENABLE_GLIBCXX)
    set(glog_CXXFLAGS "${glog_CXXFLAGS} -D_GLIBCXX_USE_CXX11_ABI=0")
else()
    set(glog_CXXFLAGS "${glog_CXXFLAGS} -D_GLIBCXX_USE_CXX11_ABI=1")
endif()

if(ENABLE_GITEE OR ENABLE_GITEE_EULER) # Channel GITEE_EULER is NOT supported now, use GITEE instead.
    set(REQ_URL "https://gitee.com/mirrors/glog/repository/archive/v0.7.1.tar.gz")
    set(SHA256 "54854d52a4a0f12a7a57f43d22457477281ef373b6487c5ac422e6303d7ff3e8")
else()
    set(REQ_URL "https://github.com/google/glog/archive/v0.7.1.tar.gz")
    set(SHA256 "00e4a87e87b7e7612f519a41e491f16623b12423620006f59f5688bfd8d13b08")
endif()

# Shared build unchanged: lite artifacts link the .so via DT_NEEDED, and ld.so ordering
# runs glog flag init before libmindspore_core_lite.so's DT_INIT log registration.
set(glog_option -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=ON -DWITH_GFLAGS=OFF
        -DCMAKE_BUILD_TYPE=Release)

if(WIN32 AND NOT MSVC)
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        set(glog_option ${glog_option} -DHAVE_DBGHELP=ON)
    endif()
endif()

# glog is a mindspore_add_pkg sub-project and does not inherit the parent
# toolchain file; pass it through so glog builds with the same compiler.
if(CMAKE_TOOLCHAIN_FILE AND NOT ANDROID_NDK)
    set(glog_option ${glog_option} "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
endif()

if(ANDROID_NDK)
    if(PLATFORM_ARM64)
        set(glog_option -DCMAKE_TOOLCHAIN_FILE=$ENV{ANDROID_NDK}/build/cmake/android.toolchain.cmake
                -DANDROID_NATIVE_API_LEVEL=19
                -DANDROID_NDK=$ENV{ANDROID_NDK}
                -DANDROID_ABI=arm64-v8a
                -DANDROID_TOOLCHAIN_NAME=aarch64-linux-android-clang
                -DANDROID_STL=${ANDROID_STR} -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} ${glog_option})
    elseif(PLATFORM_ARM32)
        set(glog_option -DCMAKE_TOOLCHAIN_FILE=$ENV{ANDROID_NDK}/build/cmake/android.toolchain.cmake
                -DANDROID_NATIVE_API_LEVEL=19
                -DANDROID_NDK=$ENV{ANDROID_NDK}
                -DANDROID_ABI=armeabi-v7a
                -DANDROID_TOOLCHAIN_NAME=aarch64-linux-android-clang
                -DANDROID_STL=${ANDROID_STR} -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE} ${glog_option})
    endif()
endif()

mindspore_add_pkg(glog
        VER 0.7.1
        LIBS ${glog_lib}
        URL ${REQ_URL}
        SHA256 ${SHA256}
        PATCHES ${glog_patch}
        CMAKE_OPTION ${glog_option})
include_directories(${glog_INC})
add_library(mindspore::glog ALIAS glog::${glog_lib})

if(MSLITE_TARGET_SITEAI)
    # SAIE produces two packages: dynamic artifacts keep the baseline shared glog, plus a
    # static glog for the fallback .a (third_party/glog and converter/lib installs read
    # glog_static_LIBPATH); its imported target does not clash with the main package.
    set(glog_static_build_type ${CMAKE_BUILD_TYPE})
    if(NOT glog_static_build_type)
        # CMAKE_BUILD_TYPE may be empty when cmake runs without build.sh; fall back to Release.
        set(glog_static_build_type Release)
    endif()
    if(glog_static_build_type STREQUAL "Debug")
        # glog 0.7's CMAKE_DEBUG_POSTFIX 'd' renames the artifact, breaking fixed-name consumers;
        # use RelWithDebInfo to keep -g without renaming.
        set(glog_static_build_type RelWithDebInfo)
    endif()
    # Forward the main package's defines (ABI/FORTIFY) including the symbol-rename one: the
    # fallback .a uses mindspore_private symbols like the main .so; integrators need the same define.
    set(glog_static_CXXFLAGS "${glog_CXXFLAGS}")
    set(glog_static_CFLAGS "${glog_CFLAGS}")
    set(glog_static_USE_STATIC_LIBS ON)
    mindspore_add_pkg(glog_static
            VER 0.7.1
            LIBS ${glog_lib}
            URL ${REQ_URL}
            SHA256 ${SHA256}
            PATCHES ${glog_patch}
            LOCAL_SRC_NAME glog
            CMAKE_OPTION ${glog_option} -DBUILD_SHARED_LIBS=OFF
                    -DCMAKE_BUILD_TYPE=${glog_static_build_type})
endif()
