/**
 * Copyright 2026, XGBoost Contributors
 */
#pragma once

#include <thrust/version.h>  // for THRUST_VERSION

#if defined(XGBOOST_USE_HIP)
#include <functional>   // for plus, equal_to, greater
#include <iterator>     // for iterator_traits, make_reverse_iterator, distance
#include <tuple>        // for tuple, make_tuple, tie, get
#include <type_traits>  // for decay_t
#include <utility>      // for forward, pair

#include <hip/hip_runtime.h>  // for __host__, __device__

// libcu++ (`cuda::std`, `cuda::proclaim_return_type`) is not available with ROCm. Map
// `cuda::std` to the standard library (constexpr functions are usable in HIP device code)
// and make `proclaim_return_type` a no-op since rocThrust deduces the return type.
namespace cuda {
namespace std {
using namespace ::std;  // NOLINT
}  // namespace std

#if !defined(XGBOOST_HIP_PROCLAIM_RETURN_TYPE_DEFINED)
#define XGBOOST_HIP_PROCLAIM_RETURN_TYPE_DEFINED 1
template <typename R, typename F>
__host__ __device__ ::std::decay_t<F> proclaim_return_type(F&& f) {
  return ::std::forward<F>(f);
}
#endif  // !defined(XGBOOST_HIP_PROCLAIM_RETURN_TYPE_DEFINED)
}  // namespace cuda
#endif  // defined(XGBOOST_USE_HIP)

#if __has_include(<cuda/iterator>)
#include <cuda/iterator>  // for constant_iterator, counting_iterator
#else
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#endif  // __has_include(<cuda/iterator>)

#if THRUST_VERSION >= 300000
#include <cuda/functional>  // for maximum
#else
#include <thrust/functional.h>  // for maximum
#endif

namespace dh {
#if __has_include(<cuda/iterator>)
using cuda::counting_iterator;
using cuda::make_constant_iterator;
using cuda::make_counting_iterator;
#else
using thrust::counting_iterator;
using thrust::make_constant_iterator;
using thrust::make_counting_iterator;
#endif  // __has_include(<cuda/iterator>)

#if THRUST_VERSION >= 300000
using cuda::maximum;
#else
using thrust::maximum;
#endif
}  // namespace dh
