# strata-split: the opt-in engine that splits EVERY layer of Qwen3.8-Flash-Next across 2-4 NVIDIA or AMD cards (sFNX, MIT,
# Copyright (c) 2026 John Fink, https://github.com/johnfink8/sfnx; third_party/sfnx/NOTICE.md).  Its own executable, one per card
# count and architecture, driven by serve/server.py through the same line protocol as `strata --serve`.  OFF by default
# (-DSTRATA_BUILD_SPLIT=ON), Linux + CUDA (sm_86) or Linux + HIP (-DSTRATA_ENABLE_HIP=ON, gfx1201: R9700, RX 9070), and nothing else
# in the tree depends on it. The HIP build compiles the same sources as HIP (FNX_HIP=1): gfx12 WMMA for the expert prompt kernel
# and the attention tiles (src/hip/mma.h, moe_mma.cuh), the driver's stream memory operations through hipStreamWrite/WaitValue32
# (src/hip/cuda.h), the rest through the tree's hip_compat shim plus src/hip/fnx_hip.h.
#
# No card ever writes into another card's memory: the buffers the cards exchange sums through live in page-locked host
# memory (src/engine.cu, src/prefill.cu), so no peer access is enabled, and tests/split/test_split_no_peer.py fails the
# build's tests if a peer API call appears in this directory.
#
#   STRATA_SPLIT_CARDS   card counts to build, e.g. "2;3" (default "2": 3 and 4 cards have not been run with the host
#                        exchange). 1 is the one-card L1 of a booster pool (src/card_split.hpp, ncard_ok): that build
#                        talks to no other card at all - no NCCL, no peer access, no ring - so it runs with no libnccl
#                        and one model-sharded card, with the L2/prefill booster as a second visible device.
#   STRATA_SPLIT_ARCH    the one compute capability the kernels are built for (default: the first number in CMAKE_CUDA_ARCHITECTURES, else 86);
#                        the engine refuses a card of any other architecture
set(STRATA_SPLIT_CARDS "2" CACHE STRING "card counts strata-split is built for (1, 2, 3, 4, 6, 8)")
set(STRATA_SPLIT_ARCH "" CACHE STRING "compute capability strata-split is built for (e.g. 86)")
set(STRATA_SPLIT_PF_JOB "64" CACHE STRING "rows of one expert per prompt-path job: 64 (default) or 128")
# (tp-opt) STRATA_SPLIT_FAT_ARCHS: extra compute capabilities to put REAL SASS for in the same executable, beside
# STRATA_SPLIT_ARCH (e.g. "120" next to 75: the RTX 5070 as an opt-in third card of a two-2080-Ti pool, which has no
# second 50-series card of its own). The device code stays written for the FNX_ARCH floor, so every listed card runs
# the same program natively; no PTX is added (-real only, a PTX program at load is a different program from the one the
# self-test ran). card_check.hpp accepts a card whose cc is in FNX_FAT_CC; empty changes nothing (upstream build).
set(STRATA_SPLIT_FAT_ARCHS "" CACHE STRING "extra compute capabilities strata-split carries SASS for (e.g. 120), empty: STRATA_SPLIT_ARCH alone")

# (tp-opt) the count the host-side unit tests and the self-test are built with: the first requested count that is at
# least two (2 when the list holds only 1). A build of strata-split-1 alone still has to be able to run these tests;
# the ring-plan and batch-plan tests ask about two or more cards, so handing them FNX_NCARD=1 would test nothing.
set(_sp_multi_card "2")
foreach(_n ${STRATA_SPLIT_CARDS})
  if(_n GREATER 1)
    set(_sp_multi_card ${_n})
    break()
  endif()
endforeach()

set(_fnx_hip OFF)
if(STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA AND NOT APPLE)
  set(_fnx_hip ON)
endif()
if(NOT _fnx_hip AND (NOT STRATA_ENABLE_CUDA OR APPLE))
  message(STATUS "STRATA_BUILD_SPLIT: needs a CUDA build (Linux, or Windows via the wincompat-ready sources) or a Linux HIP build, skipped")
  return()
endif()
# the quant header (block layouts, codebook tables): Strata's include/strata/quant/strata-quant-common.h, the split's only header from the root include/; its dot products are its own
# (src/qdot.cuh, ggml vecdotq.cuh's arithmetic), so no ggml-cuda header is on its include path
get_filename_component(_sp_quant "${CMAKE_CURRENT_SOURCE_DIR}/../../include" ABSOLUTE)
if(NOT EXISTS "${_sp_quant}/strata/quant/strata-quant-common.h")
  message(WARNING "STRATA_BUILD_SPLIT: include/strata/quant/strata-quant-common.h is missing; strata-split skipped")
  return()
endif()
if(_fnx_hip)
  # one binary per card count with a code object for each listed architecture: gfx1201 (R9700, RX 9070; run), gfx1200 (RX 9060; same ISA, not run), and RDNA3
  # gfx11-generic = gfx1100 gfx1101 gfx1102 gfx1103 in one code object (RX 7000 and the 780M iGPU; the gfx11 WMMA path, hip/mma.h FNX_WMMA_GFX11; the self-test passes on a 780M,
  # no multi-card PC has run it). Only gfx1201 is automatic
  # (strata_control/split_engine.py AUTO_SPLIT_AMD_ARCHS); on another card the engine runs src/selftest.cu before it loads the model
  # STRATA_SPLIT_HIP_ARCHS names the split engine's code objects when they are not the tree's CMAKE_HIP_ARCHITECTURES (whose list the HIP backend checks for the main
  # engine and does not know gfx11-generic); empty: the tree's list
  set(STRATA_SPLIT_HIP_ARCHS "" CACHE STRING "code objects of strata-split-N (gfx1201;gfx1200;gfx11-generic), empty: supported subset of CMAKE_HIP_ARCHITECTURES")
  set(_fnx_hip_ok gfx1100 gfx1101 gfx1102 gfx1103 gfx11-generic gfx1200 gfx1201)
  if(STRATA_SPLIT_HIP_ARCHS)
    set(_fnx_hip_archs ${STRATA_SPLIT_HIP_ARCHS})
    set(_fnx_hip_bad "")
    foreach(_a ${_fnx_hip_archs})
      if(NOT _a IN_LIST _fnx_hip_ok)
        list(APPEND _fnx_hip_bad ${_a})
      endif()
    endforeach()
    if(_fnx_hip_bad)
      message(WARNING "STRATA_BUILD_SPLIT (HIP): the split engine builds for ${_fnx_hip_ok} only (got ${_fnx_hip_archs}), skipped")
      return()
    endif()
  else()
    set(_fnx_hip_archs "")
    foreach(_a ${STRATA_HIP_ARCH_LIST})
      if(_a IN_LIST _fnx_hip_ok)
        list(APPEND _fnx_hip_archs ${_a})
      endif()
    endforeach()
    if(NOT _fnx_hip_archs)
      message(STATUS "STRATA_BUILD_SPLIT (HIP): no supported split archs in ${STRATA_HIP_ARCH_LIST} (supported: ${_fnx_hip_ok}), skipped")
      return()
    endif()
  endif()
  set(STRATA_SPLIT_ARCH 1201)   # (FNX_ARCH is only compared with 80 and 70: any HIP value takes the WMMA paths)
elseif(NOT STRATA_SPLIT_ARCH)
  string(REGEX MATCH "[0-9]+" STRATA_SPLIT_ARCH "${CMAKE_CUDA_ARCHITECTURES}")
  if(NOT STRATA_SPLIT_ARCH)
    set(STRATA_SPLIT_ARCH 86)
  endif()
endif()

set(_sp ${CMAKE_CURRENT_SOURCE_DIR})
set(_sp_engine
    ${_sp}/src/gguf.cpp ${_sp}/src/model.cpp ${_sp}/src/store.cpp ${_sp}/src/moe_mma.cu ${_sp}/src/engine.cu
  ${_sp}/src/engine_common.cu ${_sp}/src/prefill.cu ${_sp}/src/l2_offload.cu ${_sp}/src/l2_pf.cu ${_sp}/src/l2_dec.cu
  ${_sp}/src/l2_banks.cu
  ${_sp}/src/delta_apply.cu   # Step 3a: one kernel of its own, so no existing kernel's registers move (docs/step3_delta_fold_design.md 6)
  ${_sp}/src/dyn_draft.cu ${_sp}/src/tap.cpp ${_sp}/src/l8_tap.cpp ${_sp}/src/session.cpp ${_sp}/src/batch.cpp ${_sp}/tools/sfnx.cpp)
if(_fnx_hip)
  list(APPEND _sp_engine ${_sp}/src/selftest.cu)   # the kernel self-test of a card Strata has not run the split on (hip/selftest_policy.hpp)
endif()
if(_fnx_hip)
  set(_fnx_lang HIP)
else()
  set(_fnx_lang CUDA)
endif()
set_source_files_properties(${_sp}/src/gguf.cpp ${_sp}/src/model.cpp ${_sp}/src/store.cpp ${_sp}/src/session.cpp ${_sp}/src/batch.cpp
                            ${_sp}/src/tap.cpp ${_sp}/tools/sfnx.cpp PROPERTIES LANGUAGE ${_fnx_lang})
# src/l8_tap.cpp stays a host translation unit on a CUDA build: it names no kernel and launches nothing, it only copies
# a pair table and a few rows on someone else's stream. Compiled as CUDA it would add a second empty sm_75 fatbin to the
# executable, and Gate B's rule is that the resource table (logs/tmp/s3i_res.txt) keeps every line it has -- the same
# rule src/l8_tap.hpp's header states as "no new kernel". HIP still needs hipcc for hip_runtime.h, so it joins the HIP
# list below.
if(_fnx_hip)
  set_source_files_properties(${_sp}/src/l8_tap.cpp PROPERTIES LANGUAGE HIP)
endif()
if(_fnx_hip)
  set_source_files_properties(${_sp}/src/moe_mma.cu ${_sp}/src/engine.cu ${_sp}/src/engine_common.cu ${_sp}/src/prefill.cu
    ${_sp}/src/l2_offload.cu ${_sp}/src/l2_pf.cu ${_sp}/src/l2_dec.cu ${_sp}/src/dyn_draft.cu ${_sp}/src/selftest.cu
    ${_sp}/src/delta_apply.cu PROPERTIES LANGUAGE HIP)
  # l2_banks.cu is HIP-ready by construction: the driver API sits behind driver_ready(), which is false here, so a
  # HIP run keeps the plain single-allocation arena and a demote simply refuses with one line.
  set_source_files_properties(${_sp}/src/l2_banks.cu PROPERTIES LANGUAGE HIP)
endif()
# kernels.cu is compiled in nine parts (FNX_KPART), each with its share of the launchers, so the build runs in parallel
set(_sp_kparts "")
foreach(_p RANGE 0 8)
  set(_f ${CMAKE_CURRENT_BINARY_DIR}/kernels_p${_p}.cu)
  file(GENERATE OUTPUT ${_f} CONTENT "#define FNX_KPART ${_p}\n#include \"${_sp}/src/kernels.cu\"\n")
  if(_fnx_hip)
    set_source_files_properties(${_f} PROPERTIES LANGUAGE HIP GENERATED TRUE)
  endif()
  list(APPEND _sp_kparts ${_f})
endforeach()

# DFlash2 on the split (src/split/src/df2_bridge.*): the main tree's drafter (src/core/dflash2.cpp, bind() compiled out: it copies head rows between cards with
# the peer API, which this engine never calls) and its kernels, in a library of their own; the fnx sources see only df2_bridge.hpp. CUDA builds of the split
# must be configured with -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared (the engine links the shared runtime so the no-peer check can read its symbols)
set(_sp_df2 OFF)
if(TARGET strata_kernels AND TARGET strata_core)
  add_library(strata_split_df2 STATIC ${CMAKE_SOURCE_DIR}/src/core/dflash2.cpp ${_sp}/src/df2_bridge.cpp)
  target_compile_definitions(strata_split_df2 PRIVATE STRATA_DF2_NO_BIND=1)
  target_include_directories(strata_split_df2 PRIVATE ${_sp}/src)
  target_link_libraries(strata_split_df2 PUBLIC strata_kernels strata_core $<TARGET_NAME_IF_EXISTS:strata_kernels_cpu> ${_strata_gpu_runtime_target})
  set(_sp_df2 ON)
endif()

foreach(_n ${STRATA_SPLIT_CARDS})
  if(NOT _n MATCHES "^[123468]$")
    message(FATAL_ERROR "STRATA_SPLIT_CARDS: 1, 2, 3, 4, 6 or 8, not ${_n}")
  endif()
  # (tp-opt) the device code of this executable: STRATA_SPLIT_ARCH plus every extra cc in STRATA_SPLIT_FAT_ARCHS, real SASS only
  set(_split_dev_archs "${STRATA_SPLIT_ARCH}-real")
  set(_split_fat_cc "${STRATA_SPLIT_ARCH}")
  foreach(_a ${STRATA_SPLIT_FAT_ARCHS})
    if(NOT _a MATCHES "^[0-9]+$")
      message(FATAL_ERROR "STRATA_SPLIT_FAT_ARCHS: compute capabilities only, not ${_a}")
    endif()
    if(NOT _a STREQUAL STRATA_SPLIT_ARCH)
      string(APPEND _split_dev_archs ";${_a}-real")
      string(APPEND _split_fat_cc " ${_a}")
    endif()
  endforeach()
  set(_t strata-split-${_n})
  add_executable(${_t} ${_sp_engine} ${_sp_kparts}
    ${CMAKE_SOURCE_DIR}/src/dsv41/ds4_gg_cpu.cpp
    ${CMAKE_SOURCE_DIR}/src/dsv41/ds4_iq_cpu.cpp
    ${CMAKE_SOURCE_DIR}/src/dsv41/ds4_tq_cpu.cpp
    ${CMAKE_SOURCE_DIR}/src/tpopt/tp_peer.cpp)
  if(_fnx_hip)
    # HIP: src/hip first (cuda.h, mma.h stand-ins), the force-included fnx_hip.h after the tree's cuda_runtime.h shim
    target_include_directories(${_t} PRIVATE ${_sp}/src/hip ${_sp}/src ${_sp}/tools ${_sp_quant})
    target_compile_definitions(${_t} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=1
                               FNX_DIR="${_sp}")
    target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${_sp}/src/hip/fnx_hip.h>")
    target_link_libraries(${_t} PRIVATE strata_hip_runtime ${STRATA_HIP_BLAS_TARGETS})
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${_fnx_hip_archs}")
    find_package(Threads REQUIRED)
    target_link_libraries(${_t} PRIVATE Threads::Threads)
    if(_sp_df2)
      target_compile_definitions(${_t} PRIVATE FNX_DF2=1)
      target_link_libraries(${_t} PRIVATE strata_split_df2)
    endif()
    continue()
  endif()
  # (tp-opt) the vendored src/dsv41 CPU readers include ggml.h / ggml-cpu.h / ggml-common.h. ggml/src/ggml-cuda is gone since own-stack step 10, so the
  # paths are src + include only; ${_sp_quant} is engine/include, where strata/kernels/cpu/* lives (the old ${CMAKE_SOURCE_DIR}/include was the same dir)
  target_include_directories(${_t} PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant} ${_strata_ggml_root}/ggml/src ${_strata_ggml_root}/ggml/include)
  # the CUDA include directory for src/l8_tap.cpp alone (a host source, and the CUDA runtime headers come to a CUDA
  # source for free): set on the file, so no other source of this target suddenly sees a new -I
  get_target_property(_sp_cuda_inc CUDA::cuda_driver INTERFACE_INCLUDE_DIRECTORIES)
  set_source_files_properties(${_sp}/src/l8_tap.cpp PROPERTIES INCLUDE_DIRECTORIES "${_sp_cuda_inc}")
  # (tp-opt) ds4_gg_cpu.cpp calls ggml-cpu's row dots (ggml_cpu_init, ggml_row_size, ggml_get_type_traits_cpu). A release engine
  # configures no ggml at all (engine/CMakeLists.txt: "Strata: no ggml in this build"), and cmake/backends/cpu.cmake links ggml to
  # strata_kernels_cpu PUBLIC only when the build already has it. The split's CPU expert lane needs it, so ask for the vendored
  # ggml-base / ggml-cpu here (the macro comes from cmake/strata_ggml.cmake; EXCLUDE_FROM_ALL: nothing else in the tree is rebuilt).
  if(NOT TARGET ggml-base)
    enable_language(C)
    strata_ggml_configure_root()
  endif()
  target_compile_definitions(${_t} PRIVATE STRATA_DSV41_TQ_CPU=1 FNX_NCARD=${_n} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_PF_JOB=${STRATA_SPLIT_PF_JOB}
                             FNX_DIR="${_sp}" FNX_FAT_CC="${_split_fat_cc}")
  target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES "${_split_dev_archs}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17)
  find_package(Threads REQUIRED)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(${_t} PRIVATE strata_kernels_cpu strata_kernels strata_core CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
  if(TARGET ggml-cpu AND TARGET ggml-base)
    target_link_libraries(${_t} PRIVATE ggml-cpu ggml-base)
  endif()
  if(_sp_df2)
    target_compile_definitions(${_t} PRIVATE FNX_DF2=1)
    target_link_libraries(${_t} PRIVATE strata_split_df2)
  endif()
  # libcudart shared: every runtime call the binary can make is then visible to `nm -D --undefined-only` (the no-peer test reads it)
  set_target_properties(${_t} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endforeach()

# the engine's kernel self-test on one card, with no model and no engine start (cleanup 4.4; tools/selftest_main.cpp).  HIP only, off by default
# (EXCLUDE_FROM_ALL: built by name).  The engine runs the same src/selftest.cu before it loads a model on a card Strata has not run the split on;
# this is the way to ask a card that question alone:
#   cmake --build <dir> --target strata-split-selftest && <dir>/src/split/strata-split-selftest [device]     (exit 0: every test passed)
if(_fnx_hip)
  set(_nst ${_sp_multi_card})
  set(_t strata-split-selftest)
  add_executable(${_t} EXCLUDE_FROM_ALL ${_sp}/tools/selftest_main.cpp ${_sp}/src/selftest.cu ${_sp}/src/moe_mma.cu ${_sp_kparts})
  set_source_files_properties(${_sp}/tools/selftest_main.cpp ${_sp}/src/selftest.cu ${_sp}/src/moe_mma.cu PROPERTIES LANGUAGE HIP)
  target_include_directories(${_t} PRIVATE ${_sp}/src/hip ${_sp}/src ${_sp}/tools ${_sp_quant})
  target_compile_definitions(${_t} PRIVATE FNX_NCARD=${_nst} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=1
                             FNX_DIR="${_sp}")
  target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${_sp}/src/hip/fnx_hip.h>")
  target_link_libraries(${_t} PRIVATE strata_hip_runtime ${STRATA_HIP_BLAS_TARGETS})
  set_target_properties(${_t} PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${_fnx_hip_archs}")
endif()

# the CPU unit tests sFNX ships (split rule, ring plan, card checks, batch plan, rope, input parser): plain C++, no GPU
if(STRATA_BUILD_TESTS)
  set(_n0 ${_sp_multi_card})
  foreach(_tt expert_residency_test batch_plan_test pf_ring_plan_test pf_pick_test card_check_test
          rope_test sfnx_input_test peer_policy_test rccl_policy_test selftest_policy_test
          memlock_test l2_bank_pick_test tap_rules_test l2_q2_land_test l2_table_guard_test l2_park_release_test
          l2_relay_undo_test expert_fill_test l2_fold_parity_test zero_boot_seat_test l3_pool_test l3_wait_test
          zero_hydrate_test l2_pf_region_test zb_stage_parity_test l2_fill_order_test zb_row_seats_test
          zb_page_drain_test zb_fan_out_test zb_l1_split_test zb_tail_pass_test l2_bank_class_test l2_evac_book_test
          bank128_test tier_catalog_test bank128_read_test
          bank_split_test l2_naturalize_test bank128_delta_test l2_swap_plan_test delta_fold_parity_test
          conv_budget_test l4_catalog_engine_test l4_bank_fill_test l4_delta_catalog_test l4_catalog_reload_test
          l5_stage_test l6_direct_test l6_idle_test l7_adopt_test zb_cluster_fill_test l8_tap_rules_test
          zb_warm_lay_test generalized_m1_test generalized_m2_test lifecycle_sim_test l3_cow_test)
    add_executable(split_${_tt} ${_sp}/tools/${_tt}.cpp)
    # ${_sp_quant} is engine/include: generalized_m1_test reads the host-RAM planner out of
    # engine/src/tpopt/tp_opt.hpp, and that header reaches strata/kernels/cpu/cgroup_cpu.hpp for the cgroup's
    # own CPU quota. Nothing in this list looked at it before; an extra include path costs the others a search.
    target_include_directories(split_${_tt} PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant})
    target_compile_definitions(split_${_tt} PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
    target_compile_features(split_${_tt} PRIVATE cxx_std_17)
    set_target_properties(split_${_tt} PROPERTIES CUDA_ARCHITECTURES OFF)
    find_package(Threads REQUIRED)
    target_link_libraries(split_${_tt} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME split_${_tt} COMMAND split_${_tt})
  endforeach()
  # l3_cow_test is the only unit here that packs and decodes real quantized bytes, so it calls the engine's own
  # reference quantizers (src/quant/act_ref.cpp: quantize_q8_0_ref / quantize_q4_0_ref) rather than a copy of them:
  # a baked row is byte for byte what the shipped layer would have written. cmake/backends/quant.cmake:21 builds that
  # file -ffp-contract=off for exactly that bit-for-bit claim, and a desk target that built it another way would grade
  # the packer against a compiler that rounds differently. A source property is per directory scope, so this cannot
  # reach the strata_quant target the engine itself links.
  if(TARGET split_l3_cow_test)
    # Phase O2-b grades the mother ship's super-codebook types against an INDEPENDENT decoder too, not only the one
    # the packer ships with: engine/metal/src/ref_quant.cpp is ggml-quants.c's dequantize_row_iq* transcribed at
    # 3cf03257, and an encoder checked against its own decoder alone is how a wrong IQ3_XXS grid reads as a plausible
    # expert. It reads ggml's own headers (engine/third_party/ggml), and it is built with the SAME -ffp-contract as
    # this unit -- the two decoders are compared bit for bit, so they have to round the same way, while act_ref.cpp
    # below keeps -ffp-contract=off for its own byte-for-byte claim.
    target_sources(split_l3_cow_test PRIVATE ${_sp}/../quant/act_ref.cpp ${_sp}/../../metal/src/ref_quant.cpp)
    target_include_directories(split_l3_cow_test PRIVATE ${_sp}/../../metal/src ${_sp}/../../third_party/ggml)
  endif()
  set_source_files_properties(${_sp}/../quant/act_ref.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  # the packer: float32 (gate, up, down) in, one TP-sliced native quantized row plus manifest out. The desk tool of
  # the same arithmetic src/l3_cow_test.cpp grades, and the thing Phase O3's external distiller will call.
  add_executable(split_l3_cow_pack ${_sp}/tools/l3_cow_pack_main.cpp ${_sp}/../quant/act_ref.cpp)
  target_include_directories(split_l3_cow_pack PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant})
  target_compile_definitions(split_l3_cow_pack PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
  target_compile_features(split_l3_cow_pack PRIVATE cxx_std_17)
  set_target_properties(split_l3_cow_pack PROPERTIES CUDA_ARCHITECTURES OFF)
  target_link_libraries(split_l3_cow_pack PRIVATE Threads::Threads)
  # the load-time conversion's oracle tool (tests/split/convert_check.py compares its output with gguf-py on a real file; not a ctest)
  add_executable(split_convert_dump ${_sp}/tools/convert_dump.cpp ${_sp}/src/gguf.cpp)
  target_include_directories(split_convert_dump PRIVATE ${_sp}/src ${_sp}/tools)
  target_compile_definitions(split_convert_dump PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
  target_compile_features(split_convert_dump PRIVATE cxx_std_17)
  set_target_properties(split_convert_dump PROPERTIES CUDA_ARCHITECTURES OFF)
  target_link_libraries(split_convert_dump PRIVATE Threads::Threads)
  # the tool that cuts a model into 128 MiB banks and writes the ledger that came with them (a desk tool, not a ctest)
  add_executable(split_bank_split ${_sp}/tools/bank_split_main.cpp)
  target_include_directories(split_bank_split PRIVATE ${_sp}/src ${_sp}/tools)
  target_compile_definitions(split_bank_split PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
  target_compile_features(split_bank_split PRIVATE cxx_std_17)
  set_target_properties(split_bank_split PROPERTIES CUDA_ARCHITECTURES OFF)
  target_link_libraries(split_bank_split PRIVATE Threads::Threads)
  # the Step 7a stamp contract, put through its handle on the working drive (Gate C's Run 19 reads its stdout); not a ctest
  add_executable(split_l7_adopt ${_sp}/tools/l7_adopt_main.cpp)
  target_include_directories(split_l7_adopt PRIVATE ${_sp}/src ${_sp}/tools)
  target_compile_definitions(split_l7_adopt PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
  target_compile_features(split_l7_adopt PRIVATE cxx_std_17)
  set_target_properties(split_l7_adopt PROPERTIES CUDA_ARCHITECTURES OFF)
  target_link_libraries(split_l7_adopt PRIVATE Threads::Threads)
  # the weight tiles of the prompt kernel run on a GPU against the file (tests/split/tile_check.py reads its output); not a ctest
  if(NOT _fnx_hip)
    add_executable(split_moe_tile_test ${_sp}/tools/moe_tile_test.cu ${_sp}/src/gguf.cpp)
    target_include_directories(split_moe_tile_test PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant})
    target_compile_definitions(split_moe_tile_test PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0)
    target_compile_options(split_moe_tile_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    set_target_properties(split_moe_tile_test PROPERTIES CUDA_ARCHITECTURES "${STRATA_SPLIT_ARCH}-real" CUDA_STANDARD 17 CXX_STANDARD 17)
    target_link_libraries(split_moe_tile_test PRIVATE Threads::Threads)
  endif()
  # the same dots against the stored digests tools/qdot_golden.txt (written by split_qdot_test --write-golden), without ggml: the check that stays when the
  # vendored tree goes.  A ctest that skips (77) without a GPU.  CUDA only for now: the HIP build gets it once its bits were compared on a card.
  if(NOT _fnx_hip)
    add_executable(split_qdot_golden ${_sp}/tools/qdot_golden.cu)
    target_include_directories(split_qdot_golden PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant})
    target_compile_definitions(split_qdot_golden PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0)
    target_compile_options(split_qdot_golden PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    set_target_properties(split_qdot_golden PROPERTIES CUDA_ARCHITECTURES "${STRATA_SPLIT_ARCH}-real" CUDA_STANDARD 17 CXX_STANDARD 17)
    add_test(NAME split_qdot_golden COMMAND split_qdot_golden ${_sp}/tools/qdot_golden.txt)
    set_tests_properties(split_qdot_golden PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # FNX_PFX_GDN_TC's tensor-core chunk scan against the sub-chunk kernels it replaces, one card, random inputs (not a ctest: needs a GPU)
  if(NOT _fnx_hip)
    add_executable(split_gdn_tc_test ${_sp}/tools/gdn_tc_test.cu)
    target_include_directories(split_gdn_tc_test PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant})
    target_compile_definitions(split_gdn_tc_test PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0)
    target_compile_options(split_gdn_tc_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    set_target_properties(split_gdn_tc_test PROPERTIES CUDA_ARCHITECTURES "${STRATA_SPLIT_ARCH}-real" CUDA_STANDARD 17 CXX_STANDARD 17)
  endif()
  # fnx_run: sFNX's test driver (teacher-forced logits to an .lgr file, prompt/decode checks), the same engine objects with its own main
  if(NOT _fnx_hip)
    set(_sp_run_src ${_sp_engine})
    list(REMOVE_ITEM _sp_run_src ${_sp}/tools/sfnx.cpp)
    add_executable(split_fnx_run ${_sp_run_src} ${_sp}/tools/fnx_run.cpp ${_sp_kparts})
    set_source_files_properties(${_sp}/tools/fnx_run.cpp PROPERTIES LANGUAGE CUDA)
    target_include_directories(split_fnx_run PRIVATE ${_sp}/src ${_sp}/tools ${_sp_quant})
    target_compile_definitions(split_fnx_run PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_DIR="${_sp}")
    target_compile_options(split_fnx_run PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    set_target_properties(split_fnx_run PROPERTIES CUDA_ARCHITECTURES "${STRATA_SPLIT_ARCH}-real" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(split_fnx_run PRIVATE CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
    set_target_properties(split_fnx_run PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
endif()
