/// @file ode.hpp
/// @defgroup group_ode Ordinary Differential Equation Solvers
/// @brief Explicit Runge-Kutta IVP integrators (`ode45`, `ode23`) and solver option structs (`odeset`, `odeget`).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value.hpp>

#ifndef NUMKIT_ODE_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_ODE_EXPORTS)
#      define NUMKIT_ODE_API __declspec(dllexport)
#    elif defined(NUMKIT_ODE_STATIC)
#      define NUMKIT_ODE_API
#    else
#      define NUMKIT_ODE_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_ODE_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_ODE_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::ode {

/// @addtogroup group_ode
/// @{

/// @brief Register the ODE solver and options builtins into the bare namespace.
///
/// Installs `odeset`, `odeget`, `ode45`, `ode23`, and `ode15s` into \p ctx under namespace `""`.
///
/// @param ctx  Target plugin context receiving the global ODE function entries.
NUMKIT_ODE_API void install(PluginContext &ctx);

// ── Solver options ───────────────────────────────────────────────────────────

/// @brief Create or update an ODE solver options structure.
///
/// Merges any leading options structures in \p args, then applies trailing case-insensitive
/// name-value pairs (`RelTol`, `AbsTol`, `MaxStep`, `InitialStep`, `Refine`, `NormControl`,
/// `Stats`, and standard ODE option fields). Absent options default to empty (`[]`).
///
/// @param args  Zero or more leading option structs followed by field name-value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Populated struct containing canonical ODE option fields.
/// @throws numkit::Error  `numkit:odeset:badArg`, `numkit:odeset:badName`, or `numkit:odeset:unpaired`.
[[nodiscard]] NUMKIT_ODE_API Value odeset(keel::ArrayRef<Value> args = {}, keel::Allocator *mr = nullptr);

/// @brief Query a field from an ODE options structure with fallback default.
///
/// Exact field matches take priority; otherwise \p name performs an unambiguous case-insensitive
/// prefix lookup over canonical ODE option names. Empty \p opts or an empty field value returns
/// \p default_v (or `[]` when empty).
///
/// @param opts       Options struct from @ref odeset, or empty `[]`.
/// @param name       Character vector or scalar string option name / unique prefix.
/// @param default_v  Fallback value returned when \p opts or the resolved field is empty.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Resolved field value or \p default_v.
/// @throws numkit::Error  `numkit:odeget:notStruct`, `numkit:odeget:mustBeTextScalar`,
///                        `numkit:odeget:invalidName`, or `numkit:odeget:ambiguousName`.
[[nodiscard]] NUMKIT_ODE_API Value odeget(const Value &opts,
                            const Value &name,
                            const Value &default_v = Value(),
                            keel::Allocator *mr = nullptr);

// ── Explicit Runge-Kutta solvers ─────────────────────────────────────────────

/// @brief Solve non-stiff ODEs via Dormand-Prince 5(4) Runge-Kutta integration (C++ callback).
///
/// Integrates the first-order system
/// \f[
///   \frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y}), \qquad \mathbf{y}(t_0) = \mathbf{y}_0
/// \f]
/// across monotonic \p tspan using adaptive 5th-order Dormand-Prince steps with 4th-order error
/// estimation and default dense-output refinement `Refine = 4`. Two outputs yield column vector
/// `t` (`M x 1`) and solution matrix `y` (`M x D`); one output populates `outs[0]` with `t`.
///
/// @param rhs    Right-hand side callback accepting `[t, y]` and writing `dydt` into `outs[0]`.
/// @param tspan  Integration interval `[t0, tf]` or monotonic grid `[t0, ..., tf]` (finite).
/// @param y0     Initial state vector of length `D`.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[t]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  On invalid `tspan`, mismatched `AbsTol`/`rhs` size, or step/tolerance failure.
NUMKIT_ODE_API void ode45(FnHandle rhs,
                          const Value &tspan,
                          const Value &y0,
                          const Value &opts,
                          keel::MutArrayRef<Value> outs,
                          keel::Allocator *mr = nullptr);

/// @brief Solve non-stiff ODEs via Dormand-Prince 5(4) integration (plugin handle dispatch).
/// @param rhs    Callable runtime function handle value evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver struct from @ref odeset.
/// @param ctx    Active plugin context used to evaluate \p rhs.
/// @param outs   Output span receiving `[t]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
/// @throws numkit::Error  See C++ callback overload (`numkit:ode45:nullContext` if \p ctx is null).
NUMKIT_ODE_API void ode45(const Value &rhs,
                          const Value &tspan,
                          const Value &y0,
                          const Value &opts,
                          PluginContext *ctx,
                          keel::MutArrayRef<Value> outs,
                          keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode45 returning `ValueOut<N>` (`[t]` through `[t, y, te, ye, ie]`).
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback accepting `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver struct from @ref odeset.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Tuple `(t, y, ...)` supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode45(FnHandle rhs,
                                       const Value &tspan,
                                       const Value &y0,
                                       const Value &opts = Value(),
                                       keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode45(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Typed multi-output @ref ode45 returning `ValueOut<N>` using plugin handle dispatch.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Callable runtime function handle value.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Solver struct from @ref odeset (or empty `Value()`).
/// @param ctx    Active plugin context used to evaluate \p rhs.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
/// @return       Tuple `(t, y, ...)` supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode45(const Value &rhs,
                                       const Value &tspan,
                                       const Value &y0,
                                       const Value &opts,
                                       PluginContext *ctx,
                                       keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode45(rhs, tspan, y0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve moderately stiff or coarse-tolerance ODEs via Bogacki-Shampine 3(2) integration (C++ callback).
///
/// Integrates \f$ \frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y}) \f$ using adaptive 3rd-order
/// Bogacki-Shampine Runge-Kutta steps with embedded 2nd-order error estimation, FSAL evaluation,
/// and default `Refine = 1`.
///
/// @param rhs    Right-hand side callback accepting `[t, y]` and writing `dydt` into `outs[0]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector of length `D`.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[t]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  On invalid `tspan`, mismatched `AbsTol`/`rhs` size, or step/tolerance failure.
NUMKIT_ODE_API void ode23(FnHandle rhs,
                          const Value &tspan,
                          const Value &y0,
                          const Value &opts,
                          keel::MutArrayRef<Value> outs,
                          keel::Allocator *mr = nullptr);

/// @brief Solve moderately stiff ODEs via Bogacki-Shampine 3(2) integration (plugin handle dispatch).
/// @param rhs    Callable runtime function handle value evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver struct from @ref odeset.
/// @param ctx    Active plugin context used to evaluate \p rhs.
/// @param outs   Output span receiving `[t]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
/// @throws numkit::Error  See C++ callback overload (`numkit:ode23:nullContext` if \p ctx is null).
NUMKIT_ODE_API void ode23(const Value &rhs,
                          const Value &tspan,
                          const Value &y0,
                          const Value &opts,
                          PluginContext *ctx,
                          keel::MutArrayRef<Value> outs,
                          keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode23 returning `ValueOut<N>` (`[t]` through `[t, y, te, ye, ie]`).
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback accepting `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver struct from @ref odeset.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Tuple `(t, y, ...)` supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode23(FnHandle rhs,
                                       const Value &tspan,
                                       const Value &y0,
                                       const Value &opts = Value(),
                                       keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode23(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Typed multi-output @ref ode23 returning `ValueOut<N>` using plugin handle dispatch.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Callable runtime function handle value.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Solver struct from @ref odeset (or empty `Value()`).
/// @param ctx    Active plugin context used to evaluate \p rhs.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
/// @return       Tuple `(t, y, ...)` supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode23(const Value &rhs,
                                       const Value &tspan,
                                       const Value &y0,
                                       const Value &opts,
                                       PluginContext *ctx,
                                       keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode23(rhs, tspan, y0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve stiff ODEs via variable-order NDF(1..5) integration (C++ callback).
/// @param rhs    Right-hand side callback accepting `[t, y]` and writing `dydt` into `outs[0]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector of length `D`.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[t]` through `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  On invalid `tspan`, mismatched `AbsTol`/`rhs` size, or step/tolerance failure.
NUMKIT_ODE_API void ode15s(FnHandle rhs,
                           const Value &tspan,
                           const Value &y0,
                           const Value &opts,
                           keel::MutArrayRef<Value> outs,
                           keel::Allocator *mr = nullptr);

/// @brief Solve stiff ODEs via variable-order NDF(1..5) integration (plugin handle dispatch).
/// @param rhs    Callable runtime function handle value evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver struct from @ref odeset.
/// @param ctx    Active plugin context used to evaluate \p rhs.
/// @param outs   Output span receiving `[t]` through `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
/// @throws numkit::Error  See C++ callback overload (`numkit:ode15s:nullContext` if \p ctx is null).
NUMKIT_ODE_API void ode15s(const Value &rhs,
                           const Value &tspan,
                           const Value &y0,
                           const Value &opts,
                           PluginContext *ctx,
                           keel::MutArrayRef<Value> outs,
                           keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode15s returning `ValueOut<N>` (`[t]` through `[t, y, te, ye, ie]`).
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback accepting `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver struct from @ref odeset.
/// @param mr     Memory resource for output allocation (`nullptr` for process default).
/// @return       Tuple `(t, y, ...)` supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode15s(FnHandle rhs,
                                        const Value &tspan,
                                        const Value &y0,
                                        const Value &opts = Value(),
                                        keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode15s(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Typed multi-output @ref ode15s returning `ValueOut<N>` using plugin handle dispatch.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Callable runtime function handle value.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Solver struct from @ref odeset (or empty `Value()`).
/// @param ctx    Active plugin context used to evaluate \p rhs.
/// @param mr     Memory resource for output allocation (`nullptr` for context/default allocator).
/// @return       Tuple `(t, y, ...)` supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode15s(const Value &rhs,
                                        const Value &tspan,
                                        const Value &y0,
                                        const Value &opts,
                                        PluginContext *ctx,
                                        keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode15s(rhs, tspan, y0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @}

} // namespace numkit::ode
