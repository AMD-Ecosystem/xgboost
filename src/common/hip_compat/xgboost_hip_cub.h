/**
 * Copyright 2026, XGBoost Contributors
 *
 * HIP: the `cub/...` headers in this directory redirect here and expose hipCUB as `cub`.
 */
#pragma once

#include <hipcub/hipcub.hpp>
#include <hipcub/agent/single_pass_scan_operators.hpp>  // for ScanTileState, TilePrefixCallbackOp
#include <hipcub/util_allocator.hpp>                     // for CachingDeviceAllocator

namespace cub = hipcub;
