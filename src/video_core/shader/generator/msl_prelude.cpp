// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include "video_core/shader/generator/msl_prelude.h"

namespace Pica::Shader::Generator::MSL {

namespace {

// Every definition reproduces what SPIRV-Cross emitted for the GLSL construct (see the file
// comment in msl_prelude.h), so that both paths compile to the same code.
constexpr std::string_view PreludeSource = R"(#pragma clang diagnostic ignored "-Wmissing-prototypes"
#pragma clang diagnostic ignored "-Wmissing-braces"
#pragma clang diagnostic ignored "-Wunused-variable"

#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

namespace glsl {

using vec2 = float2;
using vec3 = float3;
using vec4 = float4;
using ivec2 = int2;
using ivec3 = int3;
using ivec4 = int4;
using uvec2 = uint2;
using uvec3 = uint3;
using uvec4 = uint4;
using bvec2 = bool2;
using bvec3 = bool3;
using bvec4 = bool4;
using mat4 = float4x4;

#define discard discard_fragment()

// GLSL min/max/clamp: fast:: on floats (GLSLstd450FMin/FMax/FClamp), plain on integers. The
// GLSL overloads with scalar bounds splat them (glslang does the same before SPIRV-Cross).
#define GLSL_MIN_MAX_CLAMP(T, S, NS)                                                               \
    inline T min(T a, T b) { return NS::min(a, b); }                                               \
    inline T max(T a, T b) { return NS::max(a, b); }                                               \
    inline T clamp(T x, T lo, T hi) { return NS::clamp(x, lo, hi); }
#define GLSL_MIN_MAX_CLAMP_SCALAR(T, S, NS)                                                        \
    GLSL_MIN_MAX_CLAMP(T, S, NS)                                                                   \
    inline T min(T a, S b) { return NS::min(a, T(b)); }                                            \
    inline T max(T a, S b) { return NS::max(a, T(b)); }                                            \
    inline T clamp(T x, S lo, S hi) { return NS::clamp(x, T(lo), T(hi)); }
GLSL_MIN_MAX_CLAMP(float, float, fast)
GLSL_MIN_MAX_CLAMP_SCALAR(float2, float, fast)
GLSL_MIN_MAX_CLAMP_SCALAR(float3, float, fast)
GLSL_MIN_MAX_CLAMP_SCALAR(float4, float, fast)
GLSL_MIN_MAX_CLAMP(int, int, metal)
GLSL_MIN_MAX_CLAMP_SCALAR(int2, int, metal)
GLSL_MIN_MAX_CLAMP_SCALAR(int3, int, metal)
GLSL_MIN_MAX_CLAMP_SCALAR(int4, int, metal)
GLSL_MIN_MAX_CLAMP(uint, uint, metal)
GLSL_MIN_MAX_CLAMP_SCALAR(uint2, uint, metal)
GLSL_MIN_MAX_CLAMP_SCALAR(uint3, uint, metal)
GLSL_MIN_MAX_CLAMP_SCALAR(uint4, uint, metal)
#undef GLSL_MIN_MAX_CLAMP_SCALAR
#undef GLSL_MIN_MAX_CLAMP

// GLSL mix: a float weight is splat for vectors; a boolean selector is select().
inline float mix(float x, float y, float a) { return metal::mix(x, y, a); }
#define GLSL_MIX(T)                                                                                \
    inline T mix(T x, T y, T a) { return metal::mix(x, y, a); }                                    \
    inline T mix(T x, T y, float a) { return metal::mix(x, y, T(a)); }
GLSL_MIX(float2)
GLSL_MIX(float3)
GLSL_MIX(float4)
#undef GLSL_MIX
template <typename T>
inline T mix(T x, T y, bool a) { return select(x, y, a); }
#define GLSL_MIX_BOOL(T, B)                                                                        \
    inline T mix(T x, T y, B a) { return select(x, y, a); }
GLSL_MIX_BOOL(float2, bool2)
GLSL_MIX_BOOL(float3, bool3)
GLSL_MIX_BOOL(float4, bool4)
GLSL_MIX_BOOL(int2, bool2)
GLSL_MIX_BOOL(int3, bool3)
GLSL_MIX_BOOL(int4, bool4)
GLSL_MIX_BOOL(uint2, bool2)
GLSL_MIX_BOOL(uint3, bool3)
GLSL_MIX_BOOL(uint4, bool4)
#undef GLSL_MIX_BOOL

inline float2 normalize(float2 v) { return fast::normalize(v); }
inline float3 normalize(float3 v) { return fast::normalize(v); }
inline float4 normalize(float4 v) { return fast::normalize(v); }

// GLSL mod (OpFMod) and integer % (OpSMod, the sign of the result is the sign of y).
template <typename Tx, typename Ty>
inline Tx mod(Tx x, Ty y) { return x - y * floor(x / y); }
template <typename Tx, typename Ty>
inline Tx smod(Tx x, Ty y) {
    Tx remainder = x - y * (x / y);
    return select(Tx(remainder + y), remainder, remainder == 0 || (x >= 0) == (y >= 0));
}

template <typename T>
inline T inversesqrt(T x) { return rsqrt(x); }
template <typename T>
inline T dFdx(T x) { return dfdx(x); }
template <typename T>
inline T dFdy(T x) { return dfdy(x); }

#define GLSL_BIT_CASTS(N)                                                                          \
    inline uint##N floatBitsToUint(float##N x) { return as_type<uint##N>(x); }                     \
    inline int##N floatBitsToInt(float##N x) { return as_type<int##N>(x); }                        \
    inline float##N uintBitsToFloat(uint##N x) { return as_type<float##N>(x); }                    \
    inline float##N intBitsToFloat(int##N x) { return as_type<float##N>(x); }
GLSL_BIT_CASTS()
GLSL_BIT_CASTS(2)
GLSL_BIT_CASTS(3)
GLSL_BIT_CASTS(4)
#undef GLSL_BIT_CASTS

#define GLSL_COMPARE(T, B)                                                                         \
    inline B lessThan(T a, T b) { return a < b; }                                                  \
    inline B lessThanEqual(T a, T b) { return a <= b; }                                            \
    inline B greaterThan(T a, T b) { return a > b; }                                               \
    inline B greaterThanEqual(T a, T b) { return a >= b; }                                         \
    inline B equal(T a, T b) { return a == b; }                                                    \
    inline B notEqual(T a, T b) { return a != b; }
#define GLSL_COMPARE_TYPE(T)                                                                       \
    GLSL_COMPARE(T##2, bool2)                                                                      \
    GLSL_COMPARE(T##3, bool3)                                                                      \
    GLSL_COMPARE(T##4, bool4)
GLSL_COMPARE_TYPE(float)
GLSL_COMPARE_TYPE(int)
GLSL_COMPARE_TYPE(uint)
#undef GLSL_COMPARE_TYPE
#undef GLSL_COMPARE

// Combined image samplers ([[texture(n)]] + [[sampler(n)]]). Integer textures are only read
// with texelFetch, they are the bare Metal texture.
struct sampler2D {
    texture2d<float> tex;
    sampler smp;
};
struct samplerCube {
    texturecube<float> tex;
    sampler smp;
};
using usampler2D = texture2d<uint>;
using samplerBuffer = texture_buffer<float>;

inline float4 texture(sampler2D s, float2 uv) { return s.tex.sample(s.smp, uv); }
inline float4 texture(samplerCube s, float3 dir) { return s.tex.sample(s.smp, dir); }
inline float4 textureLod(sampler2D s, float2 uv, float lod) {
    return s.tex.sample(s.smp, uv, level(lod));
}
inline float4 textureProj(sampler2D s, float3 uvw) { return s.tex.sample(s.smp, uvw.xy / uvw.z); }
// The generators only query level 0.
inline int2 textureSize(sampler2D s, int) { return int2(s.tex.get_width(), s.tex.get_height()); }
inline int2 textureSize(usampler2D t, int) { return int2(t.get_width(), t.get_height()); }
inline uint4 texelFetch(usampler2D t, int2 uv, uint lod) { return t.read(uint2(uv), lod); }
inline float4 texelFetch(samplerBuffer t, int index) { return t.read(uint(index)); }
// Subpass inputs are the current color attachment value ([[color(0)]]).
inline float4 subpassLoad(float4 value) { return value; }

} // namespace glsl

)";

bool IsIdentifierChar(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

} // Anonymous namespace

std::string_view Prelude() {
    return PreludeSource;
}

bool UsesIdentifier(std::string_view source, std::string_view name) {
    for (std::size_t pos = source.find(name); pos != std::string_view::npos;
         pos = source.find(name, pos + 1)) {
        const std::size_t end = pos + name.size();
        if ((pos == 0 || !IsIdentifierChar(source[pos - 1])) &&
            (end == source.size() || !IsIdentifierChar(source[end]))) {
            return true;
        }
    }
    return false;
}

} // namespace Pica::Shader::Generator::MSL
