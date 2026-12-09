// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include "video_core/shader/generator/msl_prelude.h"

namespace Pica::Shader::Generator::MSL {

namespace {

// Every definition reproduces what SPIRV-Cross emitted for the GLSL construct (see the file
// comment in msl_prelude.h), so that both paths compile to the same code.
//
// Compile time: Metal compiles each shader from source when its cache is cold, and every
// declaration of the prelude costs compile time in every shader, used or not. So the prelude only
// has the definitions a shader uses (PreludeParts), the overloads that would be compiled for many
// types are templates (only instantiated for the types used), and the samplers do not hold
// textures by value (a struct with a texture member instantiates the Metal texture class).
constexpr std::string_view PreludeHead = R"(#pragma clang diagnostic ignored "-Wmissing-prototypes"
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

// Combined image samplers ([[texture(n)]] + [[sampler(n)]]), referencing the entry point
// parameters. Integer textures are only read with texelFetch, they are the bare Metal texture.
template <typename Tex>
struct combined_sampler {
    thread Tex& tex;
    thread sampler& smp;
};
using sampler2D = combined_sampler<texture2d<float>>;
using samplerCube = combined_sampler<texturecube<float>>;
using usampler2D = texture2d<uint>;
using samplerBuffer = texture_buffer<float>;

// The scalar bounds of the integer min/max/clamp templates are converted to the element type of
// the vector, like with a plain overload.
template <typename T>
struct glsl_scalar {
    using type = T;
};
)";

// GLSL min/max/clamp: fast:: on floats (GLSLstd450FMin/FMax/FClamp), plain on integers. The
// GLSL overloads with scalar bounds splat them (glslang does the same before SPIRV-Cross). The
// float overloads are functions, the integer ones are templates (a non-template function is
// preferred when both match exactly, so floats never use the templates).
constexpr std::string_view PreludeMin = R"(
inline float min(float a, float b) { return fast::min(a, b); }
inline float2 min(float2 a, float2 b) { return fast::min(a, b); }
inline float3 min(float3 a, float3 b) { return fast::min(a, b); }
inline float4 min(float4 a, float4 b) { return fast::min(a, b); }
inline float2 min(float2 a, float b) { return fast::min(a, float2(b)); }
inline float3 min(float3 a, float b) { return fast::min(a, float3(b)); }
inline float4 min(float4 a, float b) { return fast::min(a, float4(b)); }
template <typename T>
inline T min(T a, T b) { return metal::min(a, b); }
template <typename T, int N>
inline vec<T, N> min(vec<T, N> a, typename glsl_scalar<T>::type b) {
    return metal::min(a, vec<T, N>(b));
}
)";

constexpr std::string_view PreludeMax = R"(
inline float max(float a, float b) { return fast::max(a, b); }
inline float2 max(float2 a, float2 b) { return fast::max(a, b); }
inline float3 max(float3 a, float3 b) { return fast::max(a, b); }
inline float4 max(float4 a, float4 b) { return fast::max(a, b); }
inline float2 max(float2 a, float b) { return fast::max(a, float2(b)); }
inline float3 max(float3 a, float b) { return fast::max(a, float3(b)); }
inline float4 max(float4 a, float b) { return fast::max(a, float4(b)); }
template <typename T>
inline T max(T a, T b) { return metal::max(a, b); }
template <typename T, int N>
inline vec<T, N> max(vec<T, N> a, typename glsl_scalar<T>::type b) {
    return metal::max(a, vec<T, N>(b));
}
)";

constexpr std::string_view PreludeClamp = R"(
inline float clamp(float x, float lo, float hi) { return fast::clamp(x, lo, hi); }
inline float2 clamp(float2 x, float2 lo, float2 hi) { return fast::clamp(x, lo, hi); }
inline float3 clamp(float3 x, float3 lo, float3 hi) { return fast::clamp(x, lo, hi); }
inline float4 clamp(float4 x, float4 lo, float4 hi) { return fast::clamp(x, lo, hi); }
inline float2 clamp(float2 x, float lo, float hi) { return fast::clamp(x, float2(lo), float2(hi)); }
inline float3 clamp(float3 x, float lo, float hi) { return fast::clamp(x, float3(lo), float3(hi)); }
inline float4 clamp(float4 x, float lo, float hi) { return fast::clamp(x, float4(lo), float4(hi)); }
template <typename T>
inline T clamp(T x, T lo, T hi) { return metal::clamp(x, lo, hi); }
template <typename T, int N>
inline vec<T, N> clamp(vec<T, N> x, typename glsl_scalar<T>::type lo,
                       typename glsl_scalar<T>::type hi) {
    return metal::clamp(x, vec<T, N>(lo), vec<T, N>(hi));
}
)";

// GLSL mix: a float weight is splat for vectors; a boolean selector is select().
constexpr std::string_view PreludeMix = R"(
inline float mix(float x, float y, float a) { return metal::mix(x, y, a); }
template <int N>
inline vec<float, N> mix(vec<float, N> x, vec<float, N> y, vec<float, N> a) {
    return metal::mix(x, y, a);
}
template <int N>
inline vec<float, N> mix(vec<float, N> x, vec<float, N> y, float a) {
    return metal::mix(x, y, vec<float, N>(a));
}
template <typename T>
inline T mix(T x, T y, bool a) { return select(x, y, a); }
template <typename T, int N>
inline vec<T, N> mix(vec<T, N> x, vec<T, N> y, vec<bool, N> a) { return select(x, y, a); }
)";

constexpr std::string_view PreludeNormalize = R"(
template <int N>
inline vec<float, N> normalize(vec<float, N> v) { return fast::normalize(v); }
)";

// GLSL mod (OpFMod) and integer % (OpSMod, the sign of the result is the sign of y).
constexpr std::string_view PreludeMod = R"(
template <typename Tx, typename Ty>
inline Tx mod(Tx x, Ty y) { return x - y * floor(x / y); }
)";

constexpr std::string_view PreludeSmod = R"(
template <typename Tx, typename Ty>
inline Tx smod(Tx x, Ty y) {
    Tx remainder = x - y * (x / y);
    return select(Tx(remainder + y), remainder, remainder == 0 || (x >= 0) == (y >= 0));
}
)";

constexpr std::string_view PreludeInverseSqrt = R"(
template <typename T>
inline T inversesqrt(T x) { return rsqrt(x); }
)";

constexpr std::string_view PreludeDFdx = R"(
template <typename T>
inline T dFdx(T x) { return dfdx(x); }
)";

constexpr std::string_view PreludeDFdy = R"(
template <typename T>
inline T dFdy(T x) { return dfdy(x); }
)";

constexpr std::string_view PreludeFloatBitsToUint = R"(
inline uint floatBitsToUint(float x) { return as_type<uint>(x); }
template <int N>
inline vec<uint, N> floatBitsToUint(vec<float, N> x) { return as_type<vec<uint, N>>(x); }
)";

constexpr std::string_view PreludeFloatBitsToInt = R"(
inline int floatBitsToInt(float x) { return as_type<int>(x); }
template <int N>
inline vec<int, N> floatBitsToInt(vec<float, N> x) { return as_type<vec<int, N>>(x); }
)";

constexpr std::string_view PreludeUintBitsToFloat = R"(
inline float uintBitsToFloat(uint x) { return as_type<float>(x); }
template <int N>
inline vec<float, N> uintBitsToFloat(vec<uint, N> x) { return as_type<vec<float, N>>(x); }
)";

constexpr std::string_view PreludeIntBitsToFloat = R"(
inline float intBitsToFloat(int x) { return as_type<float>(x); }
template <int N>
inline vec<float, N> intBitsToFloat(vec<int, N> x) { return as_type<vec<float, N>>(x); }
)";

// GLSL vector comparisons.
constexpr std::string_view PreludeLessThan = R"(
template <typename T, int N>
inline vec<bool, N> lessThan(vec<T, N> a, vec<T, N> b) { return a < b; }
)";

constexpr std::string_view PreludeLessThanEqual = R"(
template <typename T, int N>
inline vec<bool, N> lessThanEqual(vec<T, N> a, vec<T, N> b) { return a <= b; }
)";

constexpr std::string_view PreludeGreaterThan = R"(
template <typename T, int N>
inline vec<bool, N> greaterThan(vec<T, N> a, vec<T, N> b) { return a > b; }
)";

constexpr std::string_view PreludeGreaterThanEqual = R"(
template <typename T, int N>
inline vec<bool, N> greaterThanEqual(vec<T, N> a, vec<T, N> b) { return a >= b; }
)";

constexpr std::string_view PreludeEqual = R"(
template <typename T, int N>
inline vec<bool, N> equal(vec<T, N> a, vec<T, N> b) { return a == b; }
)";

constexpr std::string_view PreludeNotEqual = R"(
template <typename T, int N>
inline vec<bool, N> notEqual(vec<T, N> a, vec<T, N> b) { return a != b; }
)";

// Texture functions on the combined samplers and the integer textures.
constexpr std::string_view PreludeTexture = R"(
template <typename Tex, typename C>
inline float4 texture(combined_sampler<Tex> s, C uv) { return s.tex.sample(s.smp, uv); }
)";

constexpr std::string_view PreludeTextureLod = R"(
template <typename Tex>
inline float4 textureLod(combined_sampler<Tex> s, float2 uv, float lod) {
    return s.tex.sample(s.smp, uv, level(lod));
}
)";

constexpr std::string_view PreludeTextureProj = R"(
template <typename Tex>
inline float4 textureProj(combined_sampler<Tex> s, float3 uvw) {
    return s.tex.sample(s.smp, uvw.xy / uvw.z);
}
)";

// The generators only query level 0.
constexpr std::string_view PreludeTextureSize = R"(
template <typename Tex>
inline int2 textureSize(combined_sampler<Tex> s, int) {
    return int2(s.tex.get_width(), s.tex.get_height());
}
template <typename T>
inline int2 textureSize(texture2d<T> t, int) { return int2(t.get_width(), t.get_height()); }
)";

constexpr std::string_view PreludeTexelFetch = R"(
template <typename T>
inline vec<T, 4> texelFetch(texture2d<T> t, int2 uv, uint lod) { return t.read(uint2(uv), lod); }
template <typename T>
inline vec<T, 4> texelFetch(texture_buffer<T> t, int index) { return t.read(uint(index)); }
)";

// Subpass inputs are the current color attachment value ([[color(0)]]).
constexpr std::string_view PreludeSubpassLoad = R"(
inline float4 subpassLoad(float4 value) { return value; }
)";

/// A part of the prelude, written if the shader uses its GLSL name.
struct PreludePart {
    std::string_view name;
    std::string_view source;
};

constexpr std::array<PreludePart, 26> PreludeParts{{
    {"min", PreludeMin},
    {"max", PreludeMax},
    {"clamp", PreludeClamp},
    {"mix", PreludeMix},
    {"normalize", PreludeNormalize},
    {"mod", PreludeMod},
    {"smod", PreludeSmod},
    {"inversesqrt", PreludeInverseSqrt},
    {"dFdx", PreludeDFdx},
    {"dFdy", PreludeDFdy},
    {"floatBitsToUint", PreludeFloatBitsToUint},
    {"floatBitsToInt", PreludeFloatBitsToInt},
    {"uintBitsToFloat", PreludeUintBitsToFloat},
    {"intBitsToFloat", PreludeIntBitsToFloat},
    {"lessThan", PreludeLessThan},
    {"lessThanEqual", PreludeLessThanEqual},
    {"greaterThan", PreludeGreaterThan},
    {"greaterThanEqual", PreludeGreaterThanEqual},
    {"equal", PreludeEqual},
    {"notEqual", PreludeNotEqual},
    {"texture", PreludeTexture},
    {"textureLod", PreludeTextureLod},
    {"textureProj", PreludeTextureProj},
    {"textureSize", PreludeTextureSize},
    {"texelFetch", PreludeTexelFetch},
    {"subpassLoad", PreludeSubpassLoad},
}};

bool IsIdentifierChar(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

} // Anonymous namespace

std::string Prelude(std::string_view source) {
    std::string out{PreludeHead};
    for (const PreludePart& part : PreludeParts) {
        if (UsesIdentifier(source, part.name)) {
            out += part.source;
        }
    }
    out += "\n} // namespace glsl\n\n";
    return out;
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
