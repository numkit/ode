#pragma once

#include <keel/algo.h>
#include <keel/error.h>
#include <keel/ref.h>
#include <stem/ode.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode::detail {

struct OdeOpts {
    keel::f64              rel_tol      = 1e-3;
    keel::Array<keel::f64> abs_tol      = keel::Array<keel::f64>(1, 1e-6, nullptr);
    keel::f64              max_step     = keel::Limits<keel::f64>::infinity();
    keel::f64              initial_step = 0.0;
    keel::i32              refine       = 4;
    Value                  events_fn    = Value();
    Value                  mass         = Value();
    keel::String           m_state_dependence;
};

OdeOpts readOpts(const Value &opts, keel::i32 refine_default);

using StemOdeSolverFn = keel::Result<stem::ode::Solution> (*)(
    stem::ode::RhsFn, keel::ArrayRef<keel::f64>,
    keel::ArrayRef<keel::f64>, const stem::ode::Options &,
    keel::Allocator *);

void fillEventSink(keel::StringRef solver, const Value &events_fn,
                   keel::f64 t, const Value &yv, PluginContext *ctx,
                   stem::ode::EventSink &sink, keel::Allocator *mr);

[[noreturn]] void throwSolverError(keel::StringRef solver, keel::ErrorCode code,
                                   keel::i32 max_steps);

inline Value resolveCallable(const Value &fn, PluginContext *ctx,
                             keel::StringRef caller, keel::Allocator *&mr)
{
    PluginContext::requireContext(ctx, caller, mr);
    if (fn.isFuncHandle()) return fn;
    if (fn.isText()) {
        const keel::String name = fn.toString();
        if (!name.empty()) {
            return ctx->findExternal(name.as_ref())
                ? numkit::fn_handle::create(name.as_ref(), mr)
                : fn;
        }
    }
    throw Error(keel::format("{}: 1st argument must be a function handle", caller),
                0, 0, caller, "", keel::format("numkit:{}:fnType", caller));
}

inline Value transposeColMajorToValue(keel::ArrayRef<keel::f64> matMxD,
                                      keel::usize m, keel::usize d,
                                      keel::Allocator *mr)
{
    Value out = Value::matrix(d, m, ValueType::DOUBLE, mr);
    if (m * d == 0u || matMxD.size() < m * d) return out;
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize step = 0u; step < m; ++step) {
        for (keel::usize comp = 0u; comp < d; ++comp) {
            dst[step * d + comp] = matMxD[comp * m + step];
        }
    }
    return out;
}

inline Value transposeValueToColMajorMat(const Value &matDxM, keel::usize d, keel::usize m,
                                         keel::Allocator *mr, keel::Array<keel::f64> &outBuf)
{
    outBuf.resize(m * d);
    if (m * d == 0u) return Value();
    keel::Array<keel::f64> src(m * d, mr);
    numkit::coerce::copyAsDouble(matDxM, src.data());
    for (keel::usize step = 0u; step < m; ++step) {
        for (keel::usize comp = 0u; comp < d; ++comp) {
            outBuf[comp * m + step] = src[step * d + comp];
        }
    }
    return Value();
}

inline Value makeOdeSolStruct(const stem::ode::Solution &sol, keel::StringRef solverName,
                              keel::Allocator *mr)
{
    const keel::usize m = sol.num_points();
    const keel::usize d = sol.dim;
    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "solver", Value::fromString(solverName, mr));
    numkit::structs::setField(st, 0, "x", fromRow(sol.t.as_ref(), mr));
    numkit::structs::setField(st, 0, "y", transposeColMajorToValue(sol.y.as_ref(), m, d, mr));
    if (sol.yp.size() == m * d) {
        numkit::structs::setField(st, 0, "yp", transposeColMajorToValue(sol.yp.as_ref(), m, d, mr));
    }
    if (!sol.te.empty()) {
        numkit::structs::setField(st, 0, "xe", fromRow(sol.te.as_ref(), mr));
        numkit::structs::setField(st, 0, "ye", transposeColMajorToValue(sol.ye.as_ref(), sol.te.size(), d, mr));
        numkit::structs::setField(st, 0, "ie", fromRow(sol.ie.as_ref(), mr));
    }
    return st;
}

void runOdeComplex(StemOdeSolverFn solver_fn, keel::StringRef solver,
                   FnHandle rhs, keel::ArrayRef<keel::f64> ts,
                   const Value &y0, keel::f64 rel_tol,
                   keel::ArrayRef<keel::f64> abs_tol,
                   keel::f64 max_step, keel::f64 initial_step, keel::i32 refine,
                   const Value &events_fn, PluginContext *ctx,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr);

void runOde(StemOdeSolverFn solver_fn, keel::StringRef solver, keel::i32 refine_default,
            FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr);

void runOdeCtx(StemOdeSolverFn solver_fn, keel::StringRef solver, keel::i32 refine_default,
               const Value &rhs, const Value &tspan, const Value &y0, const Value &opts,
               PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr);

void runOdeCtxOpts(StemOdeSolverFn solver_fn, keel::StringRef solver, keel::i32 refine_default,
                   const Value &rhs, const Value &tspan, const Value &y0,
                   keel::ArrayRef<Value> opts, PluginContext *ctx,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr);

} // namespace numkit::ode::detail
