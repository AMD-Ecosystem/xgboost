/**
 * Copyright 2026, XGBoost Contributors
 *
 * HIP replacement for the libcu++ (`cuda::std`, `cuda::`) facilities used by XGBoost.
 * ROCm ships no libcu++, so the `cuda/...` headers in this directory redirect here.
 *
 * - Tuple and pair types map to rocThrust (`thrust::tuple`/`thrust::pair`), mirroring CCCL
 *   where `thrust::tuple` *is* `cuda::std::tuple`. This keeps `cuda::std::make_tuple(...)`
 *   usable with `thrust::make_zip_iterator` and friends.
 * - Everything else maps to the host standard library; constexpr functions are callable
 *   from HIP device code.
 */
#pragma once

#if defined(XGBOOST_USE_HIP)

#include <cmath>        // for isfinite, sqrt
#include <cstring>      // for memcpy
#include <functional>   // for plus, equal_to, greater
#include <iterator>     // for iterator_traits, make_reverse_iterator, distance
#include <tuple>        // for get
#include <type_traits>  // for decay_t, enable_if_t
#include <utility>      // for forward, swap
#include <variant>      // for variant, visit

#include <hip/hip_runtime.h>  // for __host__, __device__
#include <thrust/functional.h>  // for maximum, minimum
#include <thrust/system/hip/execution_policy.h>  // for par, par_nosync
#include <thrust/pair.h>        // for pair
#include <thrust/tuple.h>       // for tuple

namespace cuda {
namespace std {
using namespace ::std;  // NOLINT

using thrust::get;  // thrust::tuple, thrust::pair
using thrust::make_pair;
using thrust::make_tuple;
using thrust::pair;
using thrust::tie;
using thrust::tuple;
using thrust::tuple_element;
using thrust::tuple_size;

// libstdc++'s std::get / std::visit on a variant may call the host-only
// __throw_bad_variant_access. These get_if based versions are usable in device code.
template <std::size_t I, typename... Ts>
__host__ __device__ constexpr auto& get(::std::variant<Ts...>& v) noexcept {
  return *::std::get_if<I>(&v);
}
template <std::size_t I, typename... Ts>
__host__ __device__ constexpr auto const& get(::std::variant<Ts...> const& v) noexcept {
  return *::std::get_if<I>(&v);
}
template <typename T, typename... Ts>
__host__ __device__ constexpr T& get(::std::variant<Ts...>& v) noexcept {
  return *::std::get_if<T>(&v);
}
template <typename T, typename... Ts>
__host__ __device__ constexpr T const& get(::std::variant<Ts...> const& v) noexcept {
  return *::std::get_if<T>(&v);
}

// Standard tuple-likes still go to std::get (constexpr, so device-callable).
template <std::size_t I, typename... Ts>
__host__ __device__ constexpr decltype(auto) get(::std::tuple<Ts...>& t) noexcept {
  return ::std::get<I>(t);
}
template <std::size_t I, typename... Ts>
__host__ __device__ constexpr decltype(auto) get(::std::tuple<Ts...> const& t) noexcept {
  return ::std::get<I>(t);
}
template <std::size_t I, typename T, typename U>
__host__ __device__ constexpr decltype(auto) get(::std::pair<T, U>& p) noexcept {
  return ::std::get<I>(p);
}
template <std::size_t I, typename T, typename U>
__host__ __device__ constexpr decltype(auto) get(::std::pair<T, U> const& p) noexcept {
  return ::std::get<I>(p);
}

namespace detail {
template <std::size_t I, typename F, typename V>
__host__ __device__ constexpr decltype(auto) VisitFrom(F&& f, V& v) {
  if constexpr (I + 1 < ::std::variant_size_v<::std::remove_cv_t<V>>) {
    if (v.index() != I) {
      return VisitFrom<I + 1>(static_cast<F&&>(f), v);
    }
  }
  return static_cast<F&&>(f)(*::std::get_if<I>(&v));
}
}  // namespace detail

/** @brief Single-variant visit that is usable in device code. */
template <typename F, typename V>
__host__ __device__ constexpr decltype(auto) visit(F&& f, V&& v) {
  return detail::VisitFrom<0>(static_cast<F&&>(f), v);
}

// std::swap is not constexpr in C++17, hence not callable from device code.
template <typename T>
__host__ __device__ constexpr void swap(T& a, T& b) noexcept {
  T tmp{static_cast<T&&>(a)};
  a = static_cast<T&&>(b);
  b = static_cast<T&&>(tmp);
}

template <typename To, typename From,
          ::std::enable_if_t<sizeof(To) == sizeof(From) && ::std::is_trivially_copyable_v<To> &&
                                 ::std::is_trivially_copyable_v<From>,
                             int> = 0>
__host__ __device__ constexpr To bit_cast(From const& from) noexcept {
  return __builtin_bit_cast(To, from);
}
}  // namespace std

using thrust::maximum;
using thrust::minimum;

#if !defined(XGBOOST_HIP_PROCLAIM_RETURN_TYPE_DEFINED)
#define XGBOOST_HIP_PROCLAIM_RETURN_TYPE_DEFINED 1
// rocThrust deduces the return type, so this is a no-op.
template <typename R, typename F>
__host__ __device__ ::std::decay_t<F> proclaim_return_type(F&& f) {
  return ::std::forward<F>(f);
}
#endif  // !defined(XGBOOST_HIP_PROCLAIM_RETURN_TYPE_DEFINED)

namespace ptx {
__device__ inline unsigned get_sreg_laneid() { return __lane_id(); }
}  // namespace ptx
}  // namespace cuda

// rocThrust's thrust/system/cuda headers require CUB, so alias the HIP backend instead:
// thrust::cuda::par_nosync -> thrust::hip::par_nosync.
namespace thrust {
namespace cuda = ::thrust::hip;
}  // namespace thrust

#endif  // defined(XGBOOST_USE_HIP)
