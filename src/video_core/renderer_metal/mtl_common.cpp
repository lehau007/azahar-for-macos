// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <string>

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

NS::String* MakeNSString(std::string_view str) {
    const std::string owned{str};
    return NS::String::string(owned.c_str(), NS::UTF8StringEncoding);
}

} // namespace Metal
