#include "ode_internal.hpp"

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <stem/ode.h>

#include <numkit/ode.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>

namespace numkit::ode {

namespace detail {

void fillEventSink(const char *solver, const Value &events_fn,
                   keel::f64 t, const Value &yv, PluginContext *ctx,
                   stem::ode::EventSink &sink, keel::Allocator *mr)
{
    if (ctx == nullptr) {
        throw Error(keel::format("{}: Events handle requires active PluginContext", solver),
                    0, 0, solver, "", keel::format("numkit:{}:nullContext", solver));
    }
    Value tv = Value::scalar(t, mr);
    keel::StaticArray<Value, 2> args_buf{tv, yv};
    keel::Array<Value> ev_outs = ctx->callFunctionHandleMulti(
        events_fn, keel::ArrayRef<Value>(args_buf.data(), 2), 3u);
    if (ev_outs.empty()) {
        throw Error(keel::format("{}: Events function did not return event values", solver),
                    0, 0, solver, "", keel::format("numkit:{}:badEventsSize", solver));
    }
    const Value &val_v = ev_outs[0];
    const keel::usize ne = val_v.numel();
    sink.value.resize(ne);
    if (ne > 0) val_v.copyAsDouble(sink.value.data());
    sink.isterminal.assign(ne, 0.0);
    if (ev_outs.size() >= 2 && !ev_outs[1].isEmpty()) {
        if (ev_outs[1].numel() == 1u) {
            sink.isterminal.assign(ne, ev_outs[1].toScalar());
        } else if (ev_outs[1].numel() == ne) {
            ev_outs[1].copyAsDouble(sink.isterminal.data());
        } else {
            throw Error(keel::format("{}: Events isterminal size mismatch", solver),
                        0, 0, solver, "", keel::format("numkit:{}:badEventsSize", solver));
        }
    }
    sink.direction.assign(ne, 0.0);
    if (ev_outs.size() >= 3 && !ev_outs[2].isEmpty()) {
        if (ev_outs[2].numel() == 1u) {
            sink.direction.assign(ne, ev_outs[2].toScalar());
        } else if (ev_outs[2].numel() == ne) {
            ev_outs[2].copyAsDouble(sink.direction.data());
        } else {
            throw Error(keel::format("{}: Events direction size mismatch", solver),
                        0, 0, solver, "", keel::format("numkit:{}:badEventsSize", solver));
        }
    }
}

[[noreturn]] void throwSolverError(const char *solver, keel::ErrorCode code,
                                   keel::i32 max_steps)
{
    switch (code) {
    case keel::ErrorCode::OutOfRange:
        throw Error(keel::format("{}: exceeded {} integration steps", solver, max_steps),
                    0, 0, solver, "", keel::format("numkit:{}:tooManySteps", solver));
    case keel::ErrorCode::NotConverged:
        throw Error(keel::format("{}: integration failed to meet tolerances (step size underflow or stiff RHS)", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tooManyFailures", solver));
    default:
        throw Error(keel::format("{}: integration failed", solver),
                    0, 0, solver, "", keel::format("numkit:{}:failed", solver));
    }
}

void runOde(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
            FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize nspan = tspan.numel();
    if (nspan < 2) {
        throw Error(keel::format("{}: tspan must have at least 2 elements", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanShort", solver));
    }

    keel::Array<keel::f64> ts(nspan, mr);
    tspan.copyAsDouble(ts.data());
    switch (stem::ode::validate_tspan(keel::ArrayRef<keel::f64>(ts.data(), nspan))) {
    case stem::ode::TspanIssue::Ok:
        break;
    case stem::ode::TspanIssue::TooShort:
        throw Error(keel::format("{}: tspan must have at least 2 elements", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanShort", solver));
    case stem::ode::TspanIssue::NonFinite:
        throw Error(keel::format("{}: tspan elements must be finite", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanShort", solver));
    case stem::ode::TspanIssue::ZeroSpan:
        throw Error(keel::format("{}: tspan(end) must differ from tspan(1)", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanDegenerate", solver));
    case stem::ode::TspanIssue::NonMonotonic:
        throw Error(keel::format("{}: tspan must be strictly monotonic", solver),
                    0, 0, solver, "", keel::format("numkit:{}:tspanMono", solver));
    }

    const keel::usize d = y0.numel();
    OdeOpts O = readOpts(opts, refine_default);
    if (!O.abs_tol.empty() && O.abs_tol.size() != 1 && O.abs_tol.size() != d) {
        throw Error(keel::format("{}: AbsTol must be scalar or match length(y0)", solver),
                    0, 0, solver, "", keel::format("numkit:{}:absTolSize", solver));
    }

    if (y0.isComplex()) {
        runOdeComplex(solver_fn, solver, rhs, ts.as_ref(), y0, O.rel_tol,
                      O.abs_tol.as_ref(), O.max_step, O.initial_step, O.refine,
                      O.events_fn, ctx, outs, mr);
        return;
    }

    keel::Array<keel::f64> y_init(d, mr);
    if (d > 0) y0.copyAsDouble(y_init.data());

    stem::ode::Options kopts;
    kopts.rel_tol = O.rel_tol;
    kopts.abs_tol = keel::ArrayRef<keel::f64>(O.abs_tol.data(), O.abs_tol.size());
    kopts.max_step = O.max_step;
    kopts.initial_step = O.initial_step;
    kopts.refine = O.refine;
    kopts.max_steps = 100000;
    kopts.max_consecutive_failures = 10;

    auto events_bridge = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                             stem::ode::EventSink &sink) -> bool {
        fillEventSink(solver, O.events_fn, t, Value::fromCol(y, mr), ctx, sink, mr);
        return true;
    };
    if (!O.events_fn.isEmpty()) {
        kopts.events = events_bridge;
    }

    bool promote_complex = false;
    auto rhs_bridge = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                          keel::MutArrayRef<keel::f64> dydt) -> bool {
        const keel::usize dim = y.size();
        Value tv = Value::scalar(t, mr);
        Value yv = Value::fromCol(y, mr);
        keel::StaticArray<Value, 2> args_buf{tv, yv};
        Value out_buf;
        rhs(keel::ArrayRef<Value>(args_buf.data(), 2), keel::MutArrayRef<Value>(&out_buf, 1), mr);
        if (out_buf.numel() != dim) {
            throw Error(keel::format("{}: RHS returned {} values but expected {}",
                                     solver, out_buf.numel(), dim),
                        0, 0, solver, "", keel::format("numkit:{}:badRhsSize", solver));
        }
        if (out_buf.isComplex()) {
            promote_complex = true;
            return false;
        }
        if (dim > 0) out_buf.copyAsDouble(dydt.data());
        return true;
    };

    auto solRes = solver_fn(rhs_bridge, keel::ArrayRef<keel::f64>(ts.data(), ts.size()),
                            keel::ArrayRef<keel::f64>(y_init.data(), y_init.size()), kopts, mr);
    if (!solRes.is_ok()) {
        if (promote_complex) {
            runOdeComplex(solver_fn, solver, rhs, ts.as_ref(), y0, O.rel_tol,
                          O.abs_tol.as_ref(), O.max_step, O.initial_step, O.refine,
                          O.events_fn, ctx, outs, mr);
            return;
        }
        throwSolverError(solver, solRes.error().code, kopts.max_steps);
    }

    const stem::ode::Solution &sol = *solRes;
    if (outs.empty()) return;
    if (outs.size() == 1u) {
        outs[0] = makeOdeSolStruct(sol, solver, mr);
        return;
    }
    const keel::usize m = sol.num_points();
    Value t_val = Value::fromCol(sol.t.as_ref(), mr);
    Value y_val = Value::fromBuffer(Dims(m, d), sol.y.as_ref(), ValueType::DOUBLE, mr);
    outs[0] = keel::move(t_val);
    if (outs.size() >= 2) outs[1] = keel::move(y_val);
    if (outs.size() >= 3) {
        const keel::usize me = sol.te.size();
        outs[2] = (me == 0) ? Value::matrix(0, 1, ValueType::DOUBLE, mr)
                            : Value::fromCol(sol.te.as_ref(), mr);
        if (outs.size() >= 4) {
            outs[3] = (me == 0) ? Value::matrix(0, d, ValueType::DOUBLE, mr)
                                : Value::fromBuffer(Dims(me, d), sol.ye.as_ref(), ValueType::DOUBLE, mr);
        }
        if (outs.size() >= 5) {
            outs[4] = (me == 0) ? Value::matrix(0, 1, ValueType::DOUBLE, mr)
                                : Value::fromCol(sol.ie.as_ref(), mr);
        }
    }
}

void runOdeCtx(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
               const Value &rhs, const Value &tspan, const Value &y0, const Value &opts,
               PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runOdeCtxOpts(solver_fn, solver, refine_default, rhs, tspan, y0,
                  opts.isUnset() ? keel::ArrayRef<Value>{} : keel::ArrayRef<Value>(&opts, 1u),
                  ctx, outs, mr);
}

void runOdeCtxOpts(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
                   const Value &rhs, const Value &tspan, const Value &y0,
                   keel::ArrayRef<Value> opts, PluginContext *ctx,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireContext(ctx, solver, mr);
    const Value callable = resolveCallable(rhs, ctx, solver, mr);
    const Value optVal = (!opts.empty()) ? opts[0] : Value();
    const keel::ArrayRef<Value> extra = (opts.size() > 1u) ? opts.slice(1u) : keel::ArrayRef<Value>{};
    auto cb = [ctx, &callable, extra](keel::ArrayRef<Value> a, keel::MutArrayRef<Value> o, keel::Allocator *alloc) {
        if (extra.empty()) {
            Value r = ctx->callFunctionHandle(callable, a);
            if (!o.empty()) o[0] = keel::move(r);
            return;
        }
        keel::Array<Value> full(alloc);
        full.reserve(a.size() + extra.size());
        full.push_back(a[0]);
        full.push_back(a[1]);
        full.append(extra);
        Value r = ctx->callFunctionHandle(callable, full.as_ref());
        if (!o.empty()) o[0] = keel::move(r);
    };
    runOde(solver_fn, solver, refine_default, cb, tspan, y0, optVal, ctx, outs, mr);
}

} // namespace detail

void ode45(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode45, "ode45", 4, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode45(const Value &rhs, const Value &tspan, const Value &y0, const Value &opts,
           PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtx(&stem::ode::ode45, "ode45", 4, rhs, tspan, y0, opts, ctx, outs, mr);
}

} // namespace numkit::ode
