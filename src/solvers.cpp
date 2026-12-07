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

namespace {

struct OdeOpts {
    keel::f64              rel_tol      = 1e-3;
    keel::Array<keel::f64> abs_tol      = keel::Array<keel::f64>(1, 1e-6, nullptr);
    keel::f64              max_step     = keel::Limits<keel::f64>::infinity();
    keel::f64              initial_step = 0.0;
    keel::i32              refine       = 4;
};

OdeOpts readOpts(const Value &opts, keel::i32 refine_default)
{
    OdeOpts o;
    o.refine = refine_default;
    if (opts.isEmpty() || !opts.isStruct()) return o;
    auto getDouble = [&](const char *name, keel::f64 def) -> keel::f64 {
        if (opts.hasField(name)) {
            const Value &v = opts.field(name);
            if (!v.isEmpty()) return v.toScalar();
        }
        return def;
    };
    o.rel_tol      = getDouble("RelTol", 1e-3);
    o.max_step     = getDouble("MaxStep", keel::Limits<keel::f64>::infinity());
    o.initial_step = getDouble("InitialStep", 0.0);
    if (opts.hasField("Refine")) {
        const Value &v = opts.field("Refine");
        if (!v.isEmpty()) {
            const keel::f64 r = v.toScalar();
            o.refine = (r >= 1.0) ? keel::as<keel::i32>(r) : 1;
        }
    }
    if (opts.hasField("AbsTol")) {
        const Value &v = opts.field("AbsTol");
        if (!v.isEmpty()) {
            o.abs_tol.resize(v.numel());
            v.copyAsDouble(o.abs_tol.data());
        }
    }
    return o;
}

using StemOdeSolverFn = keel::Result<stem::ode::Solution> (*)(
    stem::ode::RhsFn, keel::ArrayRef<keel::f64>,
    keel::ArrayRef<keel::f64>, const stem::ode::Options &,
    keel::Allocator *);

void runOde(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
            keel::MutArrayRef<Value> outs, FnHandle rhs, const Value &tspan,
            const Value &y0, const Value &opts, keel::Allocator *mr)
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
    keel::Array<keel::f64> y_init(d, mr);
    if (d > 0) y0.copyAsDouble(y_init.data());

    OdeOpts O = readOpts(opts, refine_default);
    if (!O.abs_tol.empty() && O.abs_tol.size() != 1 && O.abs_tol.size() != d) {
        throw Error(keel::format("{}: AbsTol must be scalar or match length(y0)", solver),
                    0, 0, solver, "", keel::format("numkit:{}:absTolSize", solver));
    }

    stem::ode::Options kopts;
    kopts.rel_tol = O.rel_tol;
    kopts.abs_tol = keel::ArrayRef<keel::f64>(O.abs_tol.data(), O.abs_tol.size());
    kopts.max_step = O.max_step;
    kopts.initial_step = O.initial_step;
    kopts.refine = O.refine;
    kopts.max_steps = 100000;
    kopts.max_consecutive_failures = 10;

    auto rhs_bridge = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                          keel::MutArrayRef<keel::f64> dydt) -> bool {
        const keel::usize dim = y.size();
        Value tv = Value::scalar(t, mr);
        Value yv = Value::matrix(dim, 1, ValueType::DOUBLE, mr);
        if (dim > 0) keel::copy_n(y.data(), dim, yv.doubleDataMut());
        keel::StaticArray<Value, 2> args_buf{tv, yv};
        Value out_buf;
        rhs(keel::ArrayRef<Value>(args_buf.data(), 2), keel::MutArrayRef<Value>(&out_buf, 1), mr);
        if (out_buf.numel() != dim) {
            throw Error(keel::format("{}: RHS returned {} values but expected {}",
                                     solver, out_buf.numel(), dim),
                        0, 0, solver, "", keel::format("numkit:{}:badRhsSize", solver));
        }
        if (dim > 0) out_buf.copyAsDouble(dydt.data());
        return true;
    };

    auto solRes = solver_fn(rhs_bridge, keel::ArrayRef<keel::f64>(ts.data(), ts.size()),
                            keel::ArrayRef<keel::f64>(y_init.data(), y_init.size()), kopts, mr);
    if (!solRes.is_ok()) {
        switch (solRes.error().code) {
        case keel::ErrorCode::OutOfRange:
            throw Error(keel::format("{}: exceeded {} integration steps", solver, kopts.max_steps),
                        0, 0, solver, "", keel::format("numkit:{}:tooManySteps", solver));
        case keel::ErrorCode::NotConverged:
            throw Error(keel::format("{}: integration failed to meet tolerances (step size underflow or stiff RHS)", solver),
                        0, 0, solver, "", keel::format("numkit:{}:tooManyFailures", solver));
        default:
            throw Error(keel::format("{}: integration failed", solver),
                        0, 0, solver, "", keel::format("numkit:{}:failed", solver));
        }
    }

    const stem::ode::Solution &sol = *solRes;
    const keel::usize m = sol.num_points();
    Value t_val = Value::matrix(m, 1, ValueType::DOUBLE, mr);
    if (m > 0) keel::copy_n(sol.t.data(), m, t_val.doubleDataMut());
    Value y_val = Value::matrix(m, d, ValueType::DOUBLE, mr);
    if (m * d > 0) keel::copy_n(sol.y.data(), m * d, y_val.doubleDataMut());
    if (!outs.empty()) outs[0] = keel::move(t_val);
    if (outs.size() >= 2) outs[1] = keel::move(y_val);
}

void runOdeCtx(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
               keel::MutArrayRef<Value> outs, const Value &rhs, const Value &tspan,
               const Value &y0, const Value &opts, PluginContext *ctx, keel::Allocator *mr)
{
    if (!ctx) {
        throw Error(keel::format("{}: null PluginContext for handle dispatch", solver),
                    0, 0, solver, "", keel::format("numkit:{}:nullContext", solver));
    }
    if (!mr) mr = ctx->allocator();
    auto cb = [ctx, &rhs](keel::ArrayRef<Value> a, keel::MutArrayRef<Value> o, keel::Allocator *) {
        Value r = ctx->callFunctionHandle(rhs, a);
        if (!o.empty()) o[0] = keel::move(r);
    };
    runOde(solver_fn, solver, refine_default, outs, cb, tspan, y0, opts, mr);
}

} // namespace

void ode45(keel::MutArrayRef<Value> outs, FnHandle rhs, const Value &tspan,
           const Value &y0, const Value &opts, keel::Allocator *mr)
{
    runOde(&stem::ode::ode45, "ode45", 4, outs, rhs, tspan, y0, opts, mr);
}

void ode45(keel::MutArrayRef<Value> outs, const Value &rhs, const Value &tspan,
           const Value &y0, const Value &opts, PluginContext *ctx, keel::Allocator *mr)
{
    runOdeCtx(&stem::ode::ode45, "ode45", 4, outs, rhs, tspan, y0, opts, ctx, mr);
}

void ode23(keel::MutArrayRef<Value> outs, FnHandle rhs, const Value &tspan,
           const Value &y0, const Value &opts, keel::Allocator *mr)
{
    runOde(&stem::ode::ode23, "ode23", 1, outs, rhs, tspan, y0, opts, mr);
}

void ode23(keel::MutArrayRef<Value> outs, const Value &rhs, const Value &tspan,
           const Value &y0, const Value &opts, PluginContext *ctx, keel::Allocator *mr)
{
    runOdeCtx(&stem::ode::ode23, "ode23", 1, outs, rhs, tspan, y0, opts, ctx, mr);
}

} // namespace numkit::ode
