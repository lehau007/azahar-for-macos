// Copyright 2017 Citra Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <functional>
#include <string>
#include "video_core/pica/shader_setup.h"

namespace Pica::Shader::Generator::GLSL {

using RegGetter = std::function<std::string(u32)>;

/// Decompiles a PICA vertex shader program to GLSL. With `msl` set, the code is valid in the
/// MSL dialect of the Metal generators (see msl_prelude.h): the global variables and functions
/// become members of the shader struct.
std::string DecompileProgram(const Pica::ProgramCode& program_code,
                             const Pica::SwizzleData& swizzle_data, u32 main_offset,
                             const RegGetter& inputreg_getter, const RegGetter& outputreg_getter,
                             bool sanitize_mul, bool msl = false);

} // namespace Pica::Shader::Generator::GLSL
