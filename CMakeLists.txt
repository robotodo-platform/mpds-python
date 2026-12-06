cmake_minimum_required(VERSION 3.26)
project(mpds_python LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.SABIModule)
include("${Python_SITEARCH}/cython_cmake/cmake/UseCython.cmake")
find_package(mpds_core CONFIG REQUIRED)
option(MPDS_BUNDLE_RUNTIME "Link against the runtime staged in the wheel" OFF)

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
  target_link_libraries(${target} PRIVATE mpds_core::mpds_core)
  set_target_properties(${target} PROPERTIES
    OUTPUT_NAME "${name}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${directory}")
  if(MPDS_BUNDLE_RUNTIME)
    file(RELATIVE_PATH runtime_path "/${directory}" "/mpds/_runtime/lib")
    set_target_properties(${target} PROPERTIES
      INSTALL_RPATH "$ORIGIN/${runtime_path}"
      INSTALL_REMOVE_ENVIRONMENT_RPATH ON)
  else()
    set_target_properties(${target} PROPERTIES
      INSTALL_RPATH "$<TARGET_FILE_DIR:mpds_core::mpds_core>")
  endif()
  install(TARGETS ${target} LIBRARY DESTINATION "${directory}")
endforeach()
