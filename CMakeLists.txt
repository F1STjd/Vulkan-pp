cmake_minimum_required(VERSION 4.0)

if(CMAKE_VERSION VERSION_LESS "4.3.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "d0edc3af-4c50-42ea-a356-e2862fe7a444")
elseif(CMAKE_VERSION VERSION_LESS "4.4.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")
elseif(CMAKE_VERSION VERSION_LESS "4.5.0")
  set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "f35a9ac6-8463-4d38-8eec-5d6008153e7d")
endif()

project(vkpp LANGUAGES CXX)

set(VKPP_TARGET_ARCHITECTURE "x86-64-v3" CACHE STRING "Target CPU architecture for -march in Release builds (empty for none)")
if(PROJECT_IS_TOP_LEVEL AND VKPP_TARGET_ARCHITECTURE)
  add_compile_options($<$<CONFIG:Release>:-march=${VKPP_TARGET_ARCHITECTURE}>)
endif()


list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(ProjectWarnings)
# include(ProjectReflection) # reflection is not used for now
if(PROJECT_IS_TOP_LEVEL)
  include(ProjectDiagnostics)
endif()

find_package(Vulkan REQUIRED)
find_package(fastgltf CONFIG REQUIRED)
find_package(Ktx CONFIG REQUIRED)
if(NOT TARGET Vulkan::Headers)
  find_package(VulkanHeaders REQUIRED)
endif()
include(TutorialDependencies)
include(TinyObjLoader)
include(VulkanCxxModule)
include(VmaCxxModule)
include(GlmCxxModule)

add_subdirectory(vkpp)

option(
  VKPP_WITH_GPU
  "Build vkpp::gpu (fiat kernels; needs spirv-as / spirv-val)"
  OFF)
if(VKPP_WITH_GPU)
  include(FetchContent)
  if(
    NOT DEFINED FETCHCONTENT_SOURCE_DIR_FIAT
    AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fiat/CMakeLists.txt")
    set(FETCHCONTENT_SOURCE_DIR_FIAT "${CMAKE_CURRENT_SOURCE_DIR}/../fiat")
  endif()
  FetchContent_Declare(
    fiat
    GIT_REPOSITORY https://github.com/F1STjd/fiat.git
    GIT_TAG        91cca9110e2580c3c7f288a817e42000bce31fd0)
  set(FIAT_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(fiat)

  add_library(vkpp_gpu STATIC)
  add_library(vkpp::gpu ALIAS vkpp_gpu)
  target_sources(vkpp_gpu
    PUBLIC FILE_SET CXX_MODULES
      BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/vkpp
      FILES
        vkpp/gpu/gpu.cppm
        vkpp/gpu/recorder.cppm
        vkpp/gpu/workspace.cppm
        vkpp/gpu/execute.cppm
        vkpp/gpu/zip.cppm)
  target_compile_features(vkpp_gpu PUBLIC cxx_std_26)
  set_target_properties(vkpp_gpu PROPERTIES CXX_MODULE_STD ON)
  target_link_libraries(vkpp_gpu PUBLIC vkpp::vkpp fiat::fiat)
  vkpp_enable_warnings(vkpp_gpu)
  target_compile_options(vkpp_gpu PUBLIC $<$<CXX_COMPILER_ID:GNU>:-freflection>)
endif()
