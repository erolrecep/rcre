cmake_minimum_required(VERSION 3.20)
project(rcre VERSION 2.7.0 LANGUAGES C)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(RCRE_ENABLE_METAL "Build macOS Metal GPU offload backend" ON)
option(RCRE_FREESTANDING "Build freestanding no-malloc profile" OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

if(RCRE_FREESTANDING)
    add_compile_definitions(RCRE_FREESTANDING=1)
endif()

# ---------------------------------------------------------------------------
# Component Source Groups (aligned with modular Layer 0..3 headers)
# ---------------------------------------------------------------------------
set(RCRE_CORE_SRCS
    src/core/arena.c
    src/core/slice.c
    src/core/tensor.c
    src/core/adapt.c
    src/core/threadpool.c
    src/core/prof.c
    src/core/str.c
    src/hal/cpu_probe.c
    src/hal/hal_dispatch.c
    src/hal/kernels_scalar.c
    src/hal/kernels_neon.c
    src/hal/kernels_avx2.c
    src/hal/kernels_avx512.c
    src/hal/kernels_wasm.c
)

set(RCRE_IO_SRCS
    src/core/io.c
    src/core/chunked.c
    src/core/df.c
    src/core/sparse.c
    src/core/nlp.c
)

set(RCRE_MATH_SRCS
    src/core/linalg.c
    src/core/reduce.c
    src/core/sf.c
    src/core/rng.c
    src/core/fft.c
    src/core/direct.c
    src/core/krylov.c
    src/core/multigrid.c
    src/core/pde.c
    src/core/nbody.c
    src/core/mcmc.c
    src/core/stream.c
    src/core/opt.c
    src/core/pde3d.c
    src/core/dist.c
    src/extras/mpi_ctx.c
    src/extras/mpi_real.c
)

set(RCRE_CV_SRCS
    src/cv/color.c
    src/cv/geom.c
    src/cv/resize_gm.c
    src/cv/filter.c
    src/cv/fft.c
    src/cv/features.c
    src/cv/homography.c
    src/cv/optical_flow.c
    src/cv/nn.c
    src/cv/codec.c
    src/cv/onnx_subset.c
)

set(RCRE_ML_SRCS
    src/ml/linear.c
    src/ml/cluster.c
    src/ml/e_means.c
    src/ml/gbdt_infer.c
    src/ml/forest.c
    src/ml/hnsw.c
    src/ml/stat.c
    src/ml/prep.c
    src/ml/metric.c
)

set(RCRE_AI_SRCS
    src/autograd/scalar_autograd.c
    src/autograd/tensor_autograd.c
    src/nn/loss.c
    src/nn/optim.c
    src/nn/data.c
    src/nn/vis.c
    src/nn/vis_ds.c
    src/transformer/nn.c
    src/transformer/model.c
    src/transformer/kv_cache.c
    src/transformer/tokenizer.c
    src/transformer/dataset.c
    src/transformer/optim.c
    src/transformer/generate.c
    src/transformer/gguf.c
    src/transformer/llm.c
    src/gen/ae.c
    src/gen/vae.c
    src/gen/diffusion.c
    src/gen/vit_dit.c
    src/gen/text_dit.c
    src/gen/flux_ops.c
    src/gen/flux_tokenizers.c
    src/gen/flux_encoders.c
    src/gen/flux_vae.c
    src/gen/flux_dit.c
    src/gen/flux_lora.c
    src/gen/flux_dataset.c
    src/gen/flux_train.c
    src/gen/lifecycle.c
)

set(RCRE_ALL_SRCS
    ${RCRE_CORE_SRCS}
    ${RCRE_IO_SRCS}
    ${RCRE_MATH_SRCS}
    ${RCRE_CV_SRCS}
    ${RCRE_ML_SRCS}
    ${RCRE_AI_SRCS}
    src/extras/gpu_ctx.c
)

if(APPLE AND RCRE_ENABLE_METAL)
    enable_language(OBJC)
    list(APPEND RCRE_ALL_SRCS src/extras/gpu_metal.m)
else()
    list(APPEND RCRE_ALL_SRCS src/extras/gpu_stub.c)
endif()

# Component static libraries (rcre::core, rcre::io, rcre::math, rcre::cv, rcre::ml, rcre::ai)
function(rcre_add_component name srcs)
    add_library(rcre_${name} STATIC ${srcs})
    add_library(rcre::${name} ALIAS rcre_${name})
    target_include_directories(rcre_${name} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    if(NOT "${name}" STREQUAL "core")
        target_link_libraries(rcre_${name} PUBLIC rcre_core)
    endif()
    if(UNIX AND NOT APPLE)
        target_link_libraries(rcre_${name} PUBLIC m pthread)
    elseif(APPLE)
        target_link_libraries(rcre_${name} PUBLIC m)
    endif()
endfunction()

rcre_add_component(core "${RCRE_CORE_SRCS}")
rcre_add_component(io   "${RCRE_IO_SRCS}")
rcre_add_component(math "${RCRE_MATH_SRCS}")
rcre_add_component(cv   "${RCRE_CV_SRCS}")
rcre_add_component(ml   "${RCRE_ML_SRCS}")
rcre_add_component(ai   "${RCRE_AI_SRCS}")
target_link_libraries(rcre_ai PUBLIC rcre_io)

# Full unified static & shared libraries (rcre::rcre / librcre.so.2 / librcre.2.dylib)
add_library(rcre STATIC ${RCRE_ALL_SRCS})
add_library(rcre::rcre ALIAS rcre)
add_library(rcre_shared SHARED ${RCRE_ALL_SRCS})

set_target_properties(rcre_shared PROPERTIES
    OUTPUT_NAME rcre
    VERSION ${PROJECT_VERSION}
    SOVERSION 2
    C_VISIBILITY_PRESET hidden
)
target_compile_definitions(rcre_shared PRIVATE RCRE_BUILD_SHARED)

foreach(tgt rcre rcre_shared)
    target_include_directories(${tgt} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    if(UNIX AND NOT APPLE)
        target_link_libraries(${tgt} PUBLIC m pthread)
    elseif(APPLE)
        target_link_libraries(${tgt} PUBLIC m)
        if(RCRE_ENABLE_METAL)
            target_link_libraries(${tgt} PUBLIC "-framework Metal" "-framework MetalPerformanceShaders" "-framework Foundation")
        endif()
    endif()
endforeach()

# ---------------------------------------------------------------------------
# Install rules, CMake package config & pkg-config files
# ---------------------------------------------------------------------------
install(TARGETS rcre_core rcre_io rcre_math rcre_cv rcre_ml rcre_ai rcre rcre_shared
    EXPORT rcreTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT rcreTargets
    FILE rcreTargets.cmake
    NAMESPACE rcre::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rcre
)

configure_package_config_file(
    cmake/rcreConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/rcreConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rcre
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/rcreConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/rcreConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/rcreConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/rcre
)

set(RCRE_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
set(RCRE_PC_INCLUDEDIR "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
set(RCRE_PC_LIBDIR "${CMAKE_INSTALL_FULL_LIBDIR}")
set(RCRE_PC_VERSION "${PROJECT_VERSION}")
configure_file(cmake/rcre.pc.in ${CMAKE_CURRENT_BINARY_DIR}/rcre.pc @ONLY)
configure_file(cmake/rcre-core.pc.in ${CMAKE_CURRENT_BINARY_DIR}/rcre-core.pc @ONLY)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/rcre.pc
    ${CMAKE_CURRENT_BINARY_DIR}/rcre-core.pc
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
)
