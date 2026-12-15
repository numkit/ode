/// @file ode.hpp
/// @defgroup group_ode Ordinary Differential Equation Solvers
/// @brief Explicit Runge-Kutta IVP integrators (`ode45`, `ode23`) and solver option structs (`odeset`, `odeget`).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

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

/// @brief Create or update a delay differential equation options struct (`ddeset(...)`).
/// @param args  Option structs and name-value pairs forwarded to @ref odeset.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Options struct.
[[nodiscard]] NUMKIT_ODE_API Value ddeset(keel::ArrayRef<Value> args = {}, keel::Allocator *mr = nullptr);

/// @brief Query a delay differential equation option (`ddeget(...)`).
/// @param opts       Options struct or empty `[]`.
/// @param name       Option name / unambiguous prefix.
/// @param default_v  Fallback value.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Resolved option value or fallback.
[[nodiscard]] NUMKIT_ODE_API Value ddeget(const Value &opts, const Value &name, const Value &default_v = Value(), keel::Allocator *mr = nullptr);

/// @brief Create or update a boundary value problem options struct (`bvpset(...)`).
/// @param args  Option structs and name-value pairs forwarded to @ref odeset.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Options struct.
[[nodiscard]] NUMKIT_ODE_API Value bvpset(keel::ArrayRef<Value> args = {}, keel::Allocator *mr = nullptr);

/// @brief Query a boundary value problem option (`bvpget(...)`).
/// @param opts       Options struct or empty `[]`.
/// @param name       Option name / unambiguous prefix.
/// @param default_v  Fallback value.
/// @param mr         Memory resource for output allocation (`nullptr` for process default).
/// @return           Resolved option value or fallback.
[[nodiscard]] NUMKIT_ODE_API Value bvpget(const Value &opts, const Value &name, const Value &default_v = Value(), keel::Allocator *mr = nullptr);

/// @brief Solve stiff ODEs via modified Rosenbrock 2(3) integration (C++ callback).
/// @param rhs    Right-hand side callback `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for default).
NUMKIT_ODE_API void ode23s(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Solve stiff ODEs via modified Rosenbrock 2(3) integration (plugin dispatch).
/// @param rhs    Callable runtime handle evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional `[options, extra...]` arguments.
/// @param ctx    Active plugin context.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_ODE_API void ode23s(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode23s returning `ValueOut<N>`.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback.
/// @param tspan  Integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver options struct.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Tuple supporting structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode23s(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode23s(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve moderately stiff ODEs via trapezoidal rule (C++ callback).
/// @param rhs    Right-hand side callback `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for default).
NUMKIT_ODE_API void ode23t(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Solve moderately stiff ODEs via trapezoidal rule (plugin dispatch).
/// @param rhs    Callable runtime handle evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional `[options, extra...]` arguments.
/// @param ctx    Active plugin context.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_ODE_API void ode23t(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode23t returning `ValueOut<N>`.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback.
/// @param tspan  Integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver options struct.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Tuple supporting structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode23t(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode23t(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve stiff ODEs via TR-BDF2 integration (C++ callback).
/// @param rhs    Right-hand side callback `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for default).
NUMKIT_ODE_API void ode23tb(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Solve stiff ODEs via TR-BDF2 integration (plugin dispatch).
/// @param rhs    Callable runtime handle evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional `[options, extra...]` arguments.
/// @param ctx    Active plugin context.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_ODE_API void ode23tb(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode23tb returning `ValueOut<N>`.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback.
/// @param tspan  Integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver options struct.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Tuple supporting structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode23tb(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode23tb(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve non-stiff ODEs via variable-order Adams-Bashforth-Moulton PECE (C++ callback).
/// @param rhs    Right-hand side callback `[t, y]`.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver configuration struct from @ref odeset.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource for output allocation (`nullptr` for default).
NUMKIT_ODE_API void ode113(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Solve non-stiff ODEs via Adams-Bashforth-Moulton PECE (plugin dispatch).
/// @param rhs    Callable runtime handle evaluated through \p ctx.
/// @param tspan  Monotonic finite integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional `[options, extra...]` arguments.
/// @param ctx    Active plugin context.
/// @param outs   Output span receiving `[sol]`, `[t, y]`, or `[t, y, te, ye, ie]`.
/// @param mr     Memory resource (`nullptr` for context/default).
NUMKIT_ODE_API void ode113(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode113 returning `ValueOut<N>`.
/// @tparam N     Output arity (`1` through `5`, defaults to `2`).
/// @param rhs    Right-hand side callback.
/// @param tspan  Integration interval or output grid.
/// @param y0     Initial state vector.
/// @param opts   Optional solver options struct.
/// @param mr     Memory resource (`nullptr` for default).
/// @return       Tuple supporting structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 5u)
[[nodiscard]] inline ValueOut<N> ode113(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode113(rhs, tspan, y0, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Compute consistent initial conditions for fully implicit DAE `F(t, y, y') = 0`.
/// @param odefun     Callable implicit residual handle `F(t, y, yp)` evaluated through \p ctx.
/// @param t0         Initial time scalar.
/// @param y0         Initial guess for state `y0`.
/// @param fixed_y0   Logical/numeric mask fixing components of \p y0.
/// @param yp0        Initial guess for derivative `yp0`.
/// @param fixed_yp0  Logical/numeric mask fixing components of \p yp0.
/// @param opts       Optional `[options, extra...]` trailing arguments.
/// @param ctx        Active plugin context.
/// @param outs       Output slice `[y0_mod, yp0_mod, resnrm]`.
/// @param mr         Memory resource (`nullptr` for context/default).
NUMKIT_ODE_API void decic(const Value &odefun, const Value &t0, const Value &y0, const Value &fixed_y0, const Value &yp0, const Value &fixed_yp0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref decic returning consistent initial state `y0_mod`.
/// @param odefun     Callable implicit residual handle evaluated through \p ctx.
/// @param t0         Initial time scalar.
/// @param y0         Initial guess for `y0`.
/// @param fixed_y0   Fixed component mask for `y0`.
/// @param yp0        Initial guess for `yp0`.
/// @param fixed_yp0  Fixed component mask for `yp0`.
/// @param opts       Optional `[options, extra...]`.
/// @param ctx        Active plugin context.
/// @param mr         Memory resource (`nullptr` for context/default).
/// @return           Consistent initial state `y0_mod`.
[[nodiscard]] inline Value decic(const Value &odefun, const Value &t0, const Value &y0, const Value &fixed_y0, const Value &yp0, const Value &fixed_yp0, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{
    Value out;
    decic(odefun, t0, y0, fixed_y0, yp0, fixed_yp0, opts, ctx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref decic returning `ValueOut<N>` (`[y0_mod, yp0_mod, resnrm]`).
/// @tparam N         Output arity in `[2, 3]`.
/// @param odefun     Callable implicit residual handle.
/// @param t0         Initial time scalar.
/// @param y0         Initial guess for `y0`.
/// @param fixed_y0   Fixed component mask for `y0`.
/// @param yp0        Initial guess for `yp0`.
/// @param fixed_yp0  Fixed component mask for `yp0`.
/// @param opts       Optional `[options, extra...]`.
/// @param ctx        Active plugin context.
/// @param mr         Memory resource (`nullptr` for context/default).
/// @return           Tuple `[y0_mod, yp0_mod, resnrm]`.
template <keel::usize N>
requires (N >= 2u && N <= 3u)
[[nodiscard]] inline ValueOut<N> decic(const Value &odefun, const Value &t0, const Value &y0, const Value &fixed_y0, const Value &yp0, const Value &fixed_yp0, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    decic(odefun, t0, y0, fixed_y0, yp0, fixed_yp0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve fully implicit differential equations `F(t, y, y') = 0` via BDF1/BDF2 (`ode15i`).
/// @param odefun  Callable implicit residual handle `F(t, y, yp)` evaluated through \p ctx.
/// @param tspan   Monotonic finite integration interval or output grid.
/// @param y0      Consistent initial state vector.
/// @param yp0     Consistent initial derivative vector.
/// @param opts    Optional `[options, extra...]`.
/// @param ctx     Active plugin context.
/// @param outs    Output slice `[sol]` or `[t, y]`.
/// @param mr      Memory resource (`nullptr` for context/default).
NUMKIT_ODE_API void ode15i(const Value &odefun, const Value &tspan, const Value &y0, const Value &yp0, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Typed multi-output @ref ode15i returning `ValueOut<N>` (`[sol]` or `[t, y]`).
/// @tparam N      Output arity in `[1, 2]` (defaults to `2`).
/// @param odefun  Callable implicit residual handle.
/// @param tspan   Monotonic integration interval or grid.
/// @param y0      Consistent initial state vector.
/// @param yp0     Consistent initial derivative vector.
/// @param opts    Optional `[options, extra...]`.
/// @param ctx     Active plugin context.
/// @param mr      Memory resource (`nullptr` for context/default).
/// @return        Tuple supporting C++20 structured bindings.
template <keel::usize N = 2u>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> ode15i(const Value &odefun, const Value &tspan, const Value &y0, const Value &yp0, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    ode15i(odefun, tspan, y0, yp0, opts, ctx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Solve delay differential equations with constant lags (`sol = dde23(ddefun, lags, history, tspan, ...)`).
/// @param ddefun   Callable handle `f(t, y, Z)` evaluated through \p ctx.
/// @param lags     Non-negative constant lag vector.
/// @param history  History function handle, previous `sol` struct, or constant state vector.
/// @param tspan    Integration interval `[t0, tf]`.
/// @param opts     Optional `[options, extra...]`.
/// @param ctx      Active plugin context.
/// @param mr       Memory resource (`nullptr` for context/default).
/// @return         Solution structure compatible with @ref deval.
[[nodiscard]] NUMKIT_ODE_API Value dde23(const Value &ddefun, const Value &lags, const Value &history, const Value &tspan, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Evaluate ODE/DDE/BVP solution structure via cubic Hermite interpolation (`[Sxint, Spxint] = deval(sol, tint[, idx])`).
/// @param sol   Solution struct with `x`, `y`, and `yp` fields (also supports `(tint, sol)` order).
/// @param tint  Query time vector (or `sol` when order is swapped).
/// @param idx   Optional 1-based solution component index vector.
/// @param outs  Output slice `[Sxint]` or `[Sxint, Spxint]`.
/// @param mr    Memory resource (`nullptr` for default).
NUMKIT_ODE_API void deval(const Value &sol, const Value &tint, const Value &idx, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Single-output @ref deval returning interpolated values `Sxint`.
/// @param sol   Solution structure from ODE/DDE/BVP solver.
/// @param tint  Query time points.
/// @param idx   Optional 1-based component indices.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Interpolated matrix `Sxint` of size `D x numel(tint)`.
[[nodiscard]] inline Value deval(const Value &sol, const Value &tint, const Value &idx = Value(), keel::Allocator *mr = nullptr)
{
    Value out;
    deval(sol, tint, idx, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

/// @brief Typed multi-output @ref deval returning `ValueOut<N>` (`[Sxint, Spxint]`).
/// @tparam N    Output arity in `[1, 2]`.
/// @param sol   Solution structure from ODE/DDE/BVP solver.
/// @param tint  Query time points.
/// @param idx   Optional 1-based component indices.
/// @param mr    Memory resource (`nullptr` for default).
/// @return      Tuple `[Sxint, Spxint]` supporting C++20 structured bindings.
template <keel::usize N>
requires (N >= 1u && N <= 2u)
[[nodiscard]] inline ValueOut<N> deval(const Value &sol, const Value &tint, const Value &idx = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    deval(sol, tint, idx, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Build initial guess structure for boundary value problems (`solinit = bvpinit(x, yinit[, params])`).
/// @param x       Initial mesh row/column vector.
/// @param yinit   Constant initial vector, matrix `(D x M)`, or callable guess `y(x[, params])`.
/// @param params  Optional initial unknown parameter vector.
/// @param ctx     Active plugin context (required when \p yinit is callable).
/// @param mr      Memory resource (`nullptr` for context/default).
/// @return        BVP initial guess struct for @ref bvp4c / @ref bvp5c.
[[nodiscard]] NUMKIT_ODE_API Value bvpinit(const Value &x, const Value &yinit, const Value &params = Value(), PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Solve two-point boundary value problems via 4th-order collocation (`sol = bvp4c(odefun, bcfun, solinit, ...)`).
/// @param odefun   Callable ODE handle `f(x, y[, p])` evaluated through \p ctx.
/// @param bcfun    Callable BC residual handle `bc(ya, yb[, p])` evaluated through \p ctx.
/// @param solinit  Initial guess struct from @ref bvpinit.
/// @param opts     Optional `[options, extra...]`.
/// @param ctx      Active plugin context.
/// @param mr       Memory resource (`nullptr` for context/default).
/// @return         BVP solution structure compatible with @ref deval.
[[nodiscard]] NUMKIT_ODE_API Value bvp4c(const Value &odefun, const Value &bcfun, const Value &solinit, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @brief Solve two-point boundary value problems via tightened Lobatto IIIA collocation (`bvp5c`).
/// @param odefun   Callable ODE handle `f(x, y[, p])` evaluated through \p ctx.
/// @param bcfun    Callable BC residual handle `bc(ya, yb[, p])` evaluated through \p ctx.
/// @param solinit  Initial guess struct from @ref bvpinit.
/// @param opts     Optional `[options, extra...]`.
/// @param ctx      Active plugin context.
/// @param mr       Memory resource (`nullptr` for context/default).
/// @return         BVP solution structure compatible with @ref deval.
[[nodiscard]] NUMKIT_ODE_API Value bvp5c(const Value &odefun, const Value &bcfun, const Value &solinit, keel::ArrayRef<Value> opts = {}, PluginContext *ctx = nullptr, keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::ode
