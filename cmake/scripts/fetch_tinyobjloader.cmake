# Build-time sync of tiny_obj_loader.h from a pinned tinyobjloader commit.
# Invoked via: cmake -P fetch_tinyobjloader.cmake

cmake_minimum_required(VERSION 3.19)

if(NOT TINYOBJLOADER_DIR)
  message(FATAL_ERROR "TINYOBJLOADER_DIR is not set")
endif()
if(NOT CMAKE_BINARY_DIR)
  message(FATAL_ERROR "CMAKE_BINARY_DIR is not set")
endif()

set(_header "${TINYOBJLOADER_DIR}/tiny_obj_loader.h")
set(_sha_file "${TINYOBJLOADER_DIR}/.release_sha")
set(_pinned_sha "505ad69a08eac86b22b417ddf23ed1ce189d8e03")
set(_expected_hash "1d2179c6e2b477fffbe586d046d3fde02dcafe8dd4125eff61bd1d7201e62d15")
set(_raw_url "https://raw.githubusercontent.com/tinyobjloader/tinyobjloader/${_pinned_sha}/tiny_obj_loader.h")

file(MAKE_DIRECTORY "${TINYOBJLOADER_DIR}")

if(EXISTS "${_header}")
  file(SHA256 "${_header}" _actual_hash)
  if(_actual_hash STREQUAL _expected_hash)
    if(NOT EXISTS "${_sha_file}")
      file(WRITE "${_sha_file}" "${_pinned_sha}\n")
    endif()
    message(STATUS "tinyobjloader is up to date (${_pinned_sha})")
    return()
  endif()
  message(STATUS "tinyobjloader header hash mismatch (${_actual_hash}); re-downloading...")
endif()

message(STATUS "Downloading tinyobjloader (${_pinned_sha})...")

set(_header_tmp "${CMAKE_BINARY_DIR}/_tinyobjloader.h.tmp")
file(DOWNLOAD
  "${_raw_url}"
  "${_header_tmp}"
  EXPECTED_HASH "SHA256=${_expected_hash}"
  STATUS _hdr_status
  TLS_VERIFY ON)

list(GET _hdr_status 0 _hdr_code)
if(NOT _hdr_code EQUAL 0)
  list(GET _hdr_status 1 _hdr_msg)
  message(FATAL_ERROR "Failed to download tiny_obj_loader.h: ${_hdr_msg}")
endif()

file(RENAME "${_header_tmp}" "${_header}")
file(WRITE "${_sha_file}" "${_pinned_sha}\n")
message(STATUS "tinyobjloader updated to ${_pinned_sha}")
