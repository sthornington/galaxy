cmake_minimum_required(VERSION 3.24)
project(sim_lab_cuda LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
add_library(sim_lab_cuda STATIC aero.cu liquid.cu flip.cu singularity.cu paper_core.cu)
# Keep this exact feature set shared with the production-equivalent native
# validation harness. TEST_MAIN is deliberately absent from the library.
set(SIM_LAB_FLIP_DEFINITIONS
    LAB_FLIP_APIC
    LAB_FLIP_RT0_ADVECTION
    LAB_FLIP_OCCUPIED_SURFACE
    LAB_FLIP_GRID_CFL_HINT
    LAB_FLIP_PCG_GRAPH
    LAB_FLIP_P2G_WARP
    LAB_FLIP_CACHE_ONLY
    LAB_FLIP_MULTIGRID
    LAB_FLIP_WALL_REDUCTION)
set_source_files_properties(flip.cu PROPERTIES COMPILE_DEFINITIONS "${SIM_LAB_FLIP_DEFINITIONS}")
target_include_directories(sim_lab_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(sim_lab_cuda PUBLIC CUDA::cudart)
set_target_properties(sim_lab_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
install(TARGETS sim_lab_cuda ARCHIVE DESTINATION lib)
