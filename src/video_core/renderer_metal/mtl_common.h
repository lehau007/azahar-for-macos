// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

// Single include point for metal-cpp. The private implementation macros are defined in exactly
// one translation unit (mtl_common.cpp).
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

namespace Metal {

/// Owning reference to a metal-cpp object. Use Retain() when adopting an object obtained from a
/// non-owning getter, and Adopt() for objects returned by new*/alloc/copy methods.
template <typename T>
using Ref = NS::SharedPtr<T>;

template <typename T>
[[nodiscard]] Ref<T> Adopt(T* object) {
    return NS::TransferPtr(object);
}

template <typename T>
[[nodiscard]] Ref<T> Retain(T* object) {
    return NS::RetainPtr(object);
}

/// RAII autorelease pool. Every thread that calls into Metal must have one alive around the
/// calls, and long-running loops should create one per iteration (per frame).
class AutoreleasePool {
public:
    AutoreleasePool() : pool{NS::AutoreleasePool::alloc()->init()} {}
    ~AutoreleasePool() {
        pool->release();
    }
    AutoreleasePool(const AutoreleasePool&) = delete;
    AutoreleasePool& operator=(const AutoreleasePool&) = delete;

private:
    NS::AutoreleasePool* pool;
};

/// Converts a std::string_view into an autoreleased NS::String.
[[nodiscard]] NS::String* MakeNSString(std::string_view str);

} // namespace Metal
