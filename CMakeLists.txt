cmake_minimum_required(VERSION 3.26)
project(mpds_python LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.SABIModule)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
    "import pathlib, cython_cmake; print(pathlib.Path(cython_cmake.__file__).parent / 'cmake' / 'UseCython.cmake')"
  OUTPUT_VARIABLE cython_cmake_module
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE cython_cmake_result)
if(NOT cython_cmake_result EQUAL 0 OR NOT EXISTS "${cython_cmake_module}")
  message(FATAL_ERROR "Could not locate cython-cmake's UseCython.cmake")
endif()
include("${cython_cmake_module}")
find_package(mpds-core CONFIG REQUIRED)
option(MPDS_BUNDLE_RUNTIME "Link against the runtime staged in the wheel" OFF)
if(MPDS_BUNDLE_RUNTIME AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_program(PATCHELF_EXECUTABLE patchelf REQUIRED)
endif()

set(package_dir "${CMAKE_CURRENT_SOURCE_DIR}/packages")
file(GLOB_RECURSE sources CONFIGURE_DEPENDS RELATIVE "${package_dir}"
  "${package_dir}/mpds/*.py")
list(FILTER sources EXCLUDE REGEX "(^|/)(__init__\\.py|_tests/)")

foreach(source IN LISTS sources)
  string(REGEX REPLACE "\\.py$" "" module "${source}")
  string(REPLACE "/" "." module "${module}")
  string(REPLACE "." "_" target "${module}")
  get_filename_component(directory "${source}" DIRECTORY)
  get_filename_component(name "${source}" NAME_WE)
  cython_transpile("${package_dir}/${source}" LANGUAGE CXX
    MODULE_NAME "${module}" INCLUDE_DIRECTORIES "${package_dir}"
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${target}.cpp"
    OUTPUT_VARIABLE generated)
  Python_add_library(${target} MODULE USE_SABI 3.10 WITH_SOABI "${generated}")
  if(module STREQUAL "mpds.codecs.common")
    target_sources(${target} PRIVATE packages/mpds/codecs/data_python/adapter.cpp)
  endif()
  target_include_directories(${target} PRIVATE
    "${package_dir}" "${package_dir}/mpds" "${package_dir}/mpds/codecs")
  target_link_libraries(${target} PRIVATE mpds-core)
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME "${name}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${directory}")
  if(MPDS_BUNDLE_RUNTIME)
    file(RELATIVE_PATH runtime_path "/${directory}" "/mpds/_bindings/runtime/lib")
    set_target_properties(${target} PROPERTIES
      INSTALL_RPATH "$ORIGIN/${runtime_path}"
      INSTALL_REMOVE_ENVIRONMENT_RPATH ON)
  else()
    set_target_properties(${target} PROPERTIES
      INSTALL_RPATH "$<TARGET_FILE_DIR:mpds-core>")
  endif()
  install(TARGETS ${target} LIBRARY DESTINATION "${directory}")
  if(MPDS_BUNDLE_RUNTIME AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Conda's compiler specs can inject an RPATH that CMake cannot remove.
    install(CODE "execute_process(COMMAND \"${PATCHELF_EXECUTABLE}\" --force-rpath --set-rpath
      \"$ORIGIN/${runtime_path}\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${directory}/$<TARGET_FILE_NAME:${target}>\"
      COMMAND_ERROR_IS_FATAL ANY)")
  endif()
endforeach()
