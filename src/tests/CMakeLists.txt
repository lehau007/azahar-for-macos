add_executable(tests
    common/bit_field.cpp
    common/file_util.cpp
    common/param_package.cpp
    common/slot_vector.cpp
    core/core_timing.cpp
    core/file_sys/path_parser.cpp
    core/hle/kernel/hle_ipc.cpp
    core/memory/memory.cpp
    core/memory/vm_manager.cpp
    precompiled_headers.h
    audio_core/hle/hle.cpp
    audio_core/hle/source.cpp
    audio_core/lle/lle.cpp
    audio_core/audio_fixures.h
    audio_core/decoder_tests.cpp
    video_core/pica_types.cpp
    video_core/shader.cpp
    video_core/shader_setup.cpp
    audio_core/merryhime_3ds_audio/merry_audio/merry_audio.cpp
    audio_core/merryhime_3ds_audio/merry_audio/merry_audio.h
    audio_core/merryhime_3ds_audio/merry_audio/service_fixture.cpp
    audio_core/merryhime_3ds_audio/merry_audio/service_fixture.h
    audio_core/merryhime_3ds_audio/audio_test_biquad_filter.cpp
)

create_target_directory_groups(tests)

if (BSD STREQUAL "NetBSD")
    include(DisablePaxMprotect)
    disable_pax_mprotect(tests)
endif()

target_link_libraries(tests PRIVATE citra_common citra_core video_core audio_core)
target_link_libraries(tests PRIVATE ${PLATFORM_LIBRARIES} catch2 nihstro-headers Threads::Threads)

if (ENABLE_METAL)
    # Metal renderer differential tests (see docs/metal-renderer/PLAN.md)
    target_sources(tests PRIVATE
        video_core/metal/harness.cpp
        video_core/metal/harness.h
        video_core/metal/t0_harness.cpp
        video_core/metal/t1_infra.cpp
        video_core/metal/t2_texture_formats.cpp
        video_core/metal/t3_transfer.cpp
        video_core/metal/t4_shader_compile.cpp
        video_core/metal/t5_lighting_fx.cpp
        video_core/metal/t5_pipeline.cpp
        video_core/metal/t5_raster_core.cpp
        video_core/metal/t5_texturing.cpp
        video_core/metal/t6_cache_coherence.cpp
        video_core/metal/t7_present.cpp
        video_core/metal/t8_game_run.cpp
        video_core/metal/t9_async_compile.cpp
        video_core/metal/t10_stream_wrap.cpp
    )
    target_link_libraries(tests PRIVATE lodepng tsl::robin_map)
    target_include_directories(tests PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()

if (ENABLE_LIBRETRO)
    target_link_libraries(tests PRIVATE $<TARGET_OBJECTS:citra_libretro_common>)
endif()

add_test(NAME tests COMMAND tests)
if(NOT ANDROID AND (CMAKE_SYSTEM_NAME STREQUAL CMAKE_HOST_SYSTEM_NAME))
    catch_discover_tests(tests)
endif()


if (CITRA_USE_PRECOMPILED_HEADERS)
    target_precompile_headers(tests PRIVATE precompiled_headers.h)
endif()

# Bundle in-place on MSVC so dependencies can be resolved by builds.
if (MSVC)
    include(BundleTarget)
    bundle_target_in_place(tests)
endif()
