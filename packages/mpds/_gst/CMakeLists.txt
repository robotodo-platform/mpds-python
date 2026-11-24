# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.26)
project(mpds_gst_bundle LANGUAGES C)

# The Pixi wheel task builds the native SDK with Cerbero. Stage its runtime
# and codec plugins with CMake; dependency resolution belongs to the build.
if(NOT DEFINED MPDS_GST_SDK OR NOT IS_DIRECTORY "${MPDS_GST_SDK}")
    message(FATAL_ERROR "Set MPDS_GST_SDK to the Cerbero SDK prefix")
endif()
get_filename_component(sdk "${MPDS_GST_SDK}" ABSOLUTE)
find_package(PkgConfig REQUIRED)
set(ENV{PKG_CONFIG_LIBDIR} "${sdk}/lib/pkgconfig:${sdk}/lib64/pkgconfig:${sdk}/share/pkgconfig")
set(ENV{PKG_CONFIG_PATH} "")
execute_process(COMMAND "${PKG_CONFIG_EXECUTABLE}" --modversion gstreamer-1.0
    OUTPUT_VARIABLE gst_version OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT gst_version VERSION_EQUAL "1.28.9")
    message(FATAL_ERROR "Expected GStreamer 1.28.9, got ${gst_version}")
endif()
execute_process(COMMAND "${PKG_CONFIG_EXECUTABLE}" --variable=pluginsdir gstreamer-1.0
    OUTPUT_VARIABLE plugins_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${PKG_CONFIG_EXECUTABLE}" --variable=pluginscannerdir gstreamer-1.0
    OUTPUT_VARIABLE scanner_dir OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
set(scanner "${scanner_dir}/gst-plugin-scanner")
if(NOT EXISTS "${scanner}")
    message(FATAL_ERROR "GStreamer plugin scanner is missing: ${scanner}")
endif()

set(gst_modules
    gstreamer-1.0
    gstreamer-app-1.0
    gstreamer-video-1.0
    gstreamer-pbutils-1.0)
execute_process(COMMAND "${PKG_CONFIG_EXECUTABLE}" --libs-only-l ${gst_modules}
    OUTPUT_VARIABLE link_flags OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
separate_arguments(link_flags NATIVE_COMMAND "${link_flags}")
set(lib_dirs "${sdk}/lib" "${sdk}/lib64")
find_program(PATCHELF patchelf REQUIRED)
file(GLOB children LIST_DIRECTORIES true "${sdk}/lib/*" "${sdk}/lib64/*")
foreach(child IN LISTS children)
    if(IS_DIRECTORY "${child}")
        list(APPEND lib_dirs "${child}")
    endif()
endforeach()

set(index 0)
set(preload_files)
set(gst_entry "")
foreach(flag IN LISTS link_flags)
    if(NOT flag MATCHES "^-l(.+)$")
        continue()
    endif()
    set(name "${CMAKE_MATCH_1}")
    if(name IN_LIST seen_libraries)
        continue()
    endif()
    list(APPEND seen_libraries "${name}")
    unset(library CACHE)
    find_library(library NAMES "${name}" PATHS ${lib_dirs} NO_DEFAULT_PATH REQUIRED)
    file(REAL_PATH "${library}" resolved)
    get_filename_component(filename "${resolved}" NAME)
    execute_process(COMMAND "${PATCHELF}" --print-soname "${resolved}"
        OUTPUT_VARIABLE soname OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    if(soname)
        set(filename "${soname}")
    endif()
    list(APPEND preload_files "${filename}")
    if(name STREQUAL "gstreamer-1.0")
        set(gst_entry "${filename}")
    endif()
    math(EXPR index "${index} + 1")
    add_library(runtime_${index} SHARED IMPORTED)
    set_target_properties(runtime_${index} PROPERTIES IMPORTED_LOCATION "${resolved}")
    install(IMPORTED_RUNTIME_ARTIFACTS runtime_${index}
        LIBRARY DESTINATION lib)
endforeach()
if(NOT gst_entry)
    message(FATAL_ERROR "GStreamer library missing from SDK link dependencies")
endif()

file(GLOB plugins "${plugins_dir}/*.so")
list(FILTER plugins EXCLUDE REGEX "/libgstpython\\.so$")
if(NOT plugins)
    message(FATAL_ERROR "Cerbero SDK contains no GStreamer plugins")
endif()
# A partially built Cerbero prefix can contain core plugins while missing
# codecs. Refuse to publish such a wheel instead of relying on system codecs.
foreach(required_plugin IN ITEMS
        libgstvideoparsersbad.so
        libgstlibav.so
        libgstdav1d.so
        libgstx264.so
        libgstx265.so
        libgstsvtav1.so
        libgstvpx.so)
    if(NOT EXISTS "${plugins_dir}/${required_plugin}")
        message(FATAL_ERROR "Required bundled codec plugin missing: ${required_plugin}")
    endif()
endforeach()
foreach(plugin IN LISTS plugins)
    math(EXPR index "${index} + 1")
    add_library(plugin_${index} MODULE IMPORTED)
    set_target_properties(plugin_${index} PROPERTIES IMPORTED_LOCATION "${plugin}")
    install(IMPORTED_RUNTIME_ARTIFACTS plugin_${index}
        LIBRARY DESTINATION lib/gstreamer-1.0)
endforeach()

install(PROGRAMS "${scanner}" DESTINATION libexec/gstreamer-1.0)
if(IS_DIRECTORY "${sdk}/share/licenses")
    install(DIRECTORY "${sdk}/share/licenses/" DESTINATION licenses)
endif()
if(DEFINED MPDS_CORE_LIBRARY)
    if(NOT EXISTS "${MPDS_CORE_LIBRARY}")
        message(FATAL_ERROR "MPDS core library is missing: ${MPDS_CORE_LIBRARY}")
    endif()
    install(FILES "${MPDS_CORE_LIBRARY}" DESTINATION lib RENAME libmpds_core.so)
endif()
# CMake's dependency resolver can prefer host copies of SONAMEs. Include the
# Cerbero SDK's top-level shared libraries instead, without recursively
# copying unrelated SDK directories such as Python site-packages.
file(GLOB sdk_shared_libraries
    "${sdk}/lib64/*.so*" "${sdk}/lib/*.so*")
list(FILTER sdk_shared_libraries EXCLUDE REGEX "\\.debuginfo$")
install(FILES ${sdk_shared_libraries} DESTINATION lib)
foreach(lib_dir IN ITEMS "${sdk}/lib64" "${sdk}/lib")
    # Cerbero's libproxy shared library has a direct DT_NEEDED on this
    # backend, which normally lives in a subdirectory of the SDK.
    if(EXISTS "${lib_dir}/libproxy/libpxbackend-1.0.so")
        install(FILES "${lib_dir}/libproxy/libpxbackend-1.0.so" DESTINATION lib)
    endif()
endforeach()

list(REVERSE preload_files)
set(preload_json "")
foreach(name IN LISTS preload_files)
    if(preload_json)
        string(APPEND preload_json ", ")
    endif()
    string(APPEND preload_json "\"${name}\"")
endforeach()

set(runtime_install [=[
    set(lib_root "${CMAKE_INSTALL_PREFIX}/lib")
    file(GLOB_RECURSE native_files "${lib_root}/*.so*")
    foreach(native IN LISTS native_files)
        # Wheels do not preserve native symlinks. Keep only SONAME filenames
        # so the loader cannot map a second copy of the same library.
        if(IS_SYMLINK "${native}")
            file(REMOVE "${native}")
            continue()
        endif()
        if(IS_DIRECTORY "${native}")
            continue()
        endif()
        get_filename_component(parent "${native}" DIRECTORY)
        file(RELATIVE_PATH relative "${parent}" "${lib_root}")
        if(relative STREQUAL "")
            set(rpath "$ORIGIN")
        else()
            set(rpath "$ORIGIN/${relative}")
        endif()
        execute_process(COMMAND "@PATCHELF@" --force-rpath --set-rpath "${rpath}" "${native}"
            COMMAND_ERROR_IS_FATAL ANY)
        # Dynamic GStreamer plugins require the original DT_NEEDED SONAME.
        # Installing only the fully versioned library breaks the scanner's
        # independent process and causes external plugins to load host copies.
        execute_process(COMMAND "@PATCHELF@" --print-soname "${native}"
            OUTPUT_VARIABLE soname OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE soname_status)
        if(parent STREQUAL lib_root AND soname_status EQUAL 0
                AND soname MATCHES "^[^/]+[.]so([.].+)?$")
            get_filename_component(filename "${native}" NAME)
            if(NOT filename STREQUAL soname)
                if(IS_SYMLINK "${lib_root}/${soname}")
                    file(REMOVE "${lib_root}/${soname}")
                elseif(EXISTS "${lib_root}/${soname}")
                    message(FATAL_ERROR "Duplicate shared library: ${soname}")
                endif()
                file(RENAME "${native}" "${lib_root}/${soname}")
            endif()
        endif()
    endforeach()
    execute_process(COMMAND "@PATCHELF@" --force-rpath --set-rpath
        "$ORIGIN/../../lib" "${CMAKE_INSTALL_PREFIX}/libexec/gstreamer-1.0/gst-plugin-scanner"
        COMMAND_ERROR_IS_FATAL ANY)
    file(WRITE "${lib_root}/runtime.json" [==[
{
  "version": "@GST_VERSION@",
  "library": "@GST_ENTRY@",
  "plugin_directory": "gstreamer-1.0",
  "libraries": [@PRELOAD_JSON@]
}
]==])
]=])
set(GST_VERSION "${gst_version}")
set(GST_ENTRY "${gst_entry}")
set(PRELOAD_JSON "${preload_json}")
string(CONFIGURE "${runtime_install}" runtime_install @ONLY)
install(CODE "${runtime_install}")
