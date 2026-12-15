#include "ode_solvers_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <stem/ode.h>
#include <numkit/ode.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode {

void decic(const Value &odefun, const Value &t0Val, const Value &y0Val, const Value &fixedY0Val,
           const Value &yp0Val, const Value &fixedYp0Val, keel::ArrayRef<Value> opts,
           PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireContext(ctx, "decic", mr);
    const Value fn = detail::resolveCallable(odefun, ctx, "decic", mr);
    const keel::f64 t0 = argcheck::expectedReal(t0Val, 2, "t0", "decic");
    argcheck::requireNumericOrLogical(y0Val, "decic", "y0", 3, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    argcheck::requireNumericOrLogical(yp0Val, "decic", "yp0", 5, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    const keel::usize n = y0Val.numel();
    if (yp0Val.numel() != n) {
        throw Error("decic: y0 and yp0 must have the same length",
                    0, 0, "decic", "", "numkit:decic:shapeMismatch");
    }

    const Value optVal = (!opts.empty()) ? opts[0] : Value();
    const keel::ArrayRef<Value> extra = (opts.size() > 1u) ? opts.slice(1u) : keel::ArrayRef<Value>{};
    const detail::OdeOpts o = detail::readOpts(optVal, 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> y0(n, sa), yp0(n, sa);
    keel::Array<keel::u8> fy(n, sa), fyp(n, sa);
    coerce::copyAsDouble(y0Val, y0.data());
    coerce::copyAsDouble(yp0Val, yp0.data());
    detail::readFixedFlags(fixedY0Val, n, fy, sa);
    detail::readFixedFlags(fixedYp0Val, n, fyp, sa);

    stem::ode::Options kopts;
    kopts.rel_tol = o.rel_tol;
    kopts.abs_tol = keel::ArrayRef<keel::f64>(o.abs_tol.data(), o.abs_tol.size());

    auto impFn = [&](keel::f64 t, keel::ArrayRef<keel::f64> y, keel::ArrayRef<keel::f64> yp,
                     keel::MutArrayRef<keel::f64> resOut) -> bool {
        keel::Array<Value> a(sa);
        a.reserve(3u + extra.size());
        a.push_back(Value::scalar(t, mr));
        a.push_back(fromCol(y, mr));
        a.push_back(fromCol(yp, mr));
        a.append(extra);
        const Value r = ctx->callFunctionHandle(fn, a.as_ref());
        if ((!r.isNumeric() && !r.isLogical()) || r.numel() != resOut.size()) return false;
        if (!resOut.empty()) coerce::copyAsDouble(r, resOut.data());
        return true;
    };

    const auto res = stem::ode::decic(
        impFn, t0, y0.as_ref(), fy.as_ref(), yp0.as_ref(), fyp.as_ref(), kopts, sa);
    if (!res.is_ok()) {
        throw Error("decic: failed to compute consistent initial conditions",
                    0, 0, "decic", "", "numkit:decic:failed");
    }
    if (!outs.empty()) outs[0] = fromCol(res->y0_mod.as_ref(), mr);
    if (outs.size() >= 2u) outs[1] = fromCol(res->yp0_mod.as_ref(), mr);
    if (outs.size() >= 3u) outs[2] = Value::scalar(res->resnorm, mr);
}

void ode15i(const Value &odefun, const Value &tspan, const Value &y0Val, const Value &yp0Val,
            keel::ArrayRef<Value> opts, PluginContext *ctx,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    PluginContext::requireContext(ctx, "ode15i", mr);
    const Value fn = detail::resolveCallable(odefun, ctx, "ode15i", mr);
    argcheck::requireNumericOrLogical(tspan, "ode15i", "tspan", 2, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    argcheck::requireNumericOrLogical(y0Val, "ode15i", "y0", 3, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    argcheck::requireNumericOrLogical(yp0Val, "ode15i", "yp0", 4, argcheck::Attr::Real | argcheck::Attr::Nonempty);

    const keel::usize n = y0Val.numel();
    if (yp0Val.numel() != n) {
        throw Error("ode15i: y0 and yp0 must have the same length",
                    0, 0, "ode15i", "", "numkit:ode15i:shapeMismatch");
    }

    const Value optVal = (!opts.empty()) ? opts[0] : Value();
    const keel::ArrayRef<Value> extra = (opts.size() > 1u) ? opts.slice(1u) : keel::ArrayRef<Value>{};
    const detail::OdeOpts o = detail::readOpts(optVal, 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> ts(sa), y0(n, sa), yp0(n, sa);
    detail::readVecDoubles(tspan, ts, sa);
    coerce::copyAsDouble(y0Val, y0.data());
    coerce::copyAsDouble(yp0Val, yp0.data());

    stem::ode::Options kopts;
    kopts.rel_tol = o.rel_tol;
    kopts.abs_tol = keel::ArrayRef<keel::f64>(o.abs_tol.data(), o.abs_tol.size());
    kopts.max_step = o.max_step;
    kopts.initial_step = o.initial_step;
    kopts.max_steps = 50000;

    auto impFn = [&](keel::f64 t, keel::ArrayRef<keel::f64> y, keel::ArrayRef<keel::f64> yp,
                     keel::MutArrayRef<keel::f64> resOut) -> bool {
        keel::Array<Value> a(sa);
        a.reserve(3u + extra.size());
        a.push_back(Value::scalar(t, mr));
        a.push_back(fromCol(y, mr));
        a.push_back(fromCol(yp, mr));
        a.append(extra);
        const Value r = ctx->callFunctionHandle(fn, a.as_ref());
        if ((!r.isNumeric() && !r.isLogical()) || r.numel() != resOut.size()) return false;
        if (!resOut.empty()) coerce::copyAsDouble(r, resOut.data());
        return true;
    };

    const auto solRes = stem::ode::ode15i(
        impFn, ts.as_ref(), y0.as_ref(), yp0.as_ref(), kopts, sa);
    if (!solRes.is_ok()) {
        detail::throwSolverError("ode15i", solRes.error().code, kopts.max_steps);
    }
    if (outs.empty()) return;
    if (outs.size() == 1u) {
        outs[0] = detail::makeOdeSolStruct(*solRes, "ode15i", mr);
        return;
    }
    const keel::usize m = solRes->num_points();
    outs[0] = fromCol(solRes->t.as_ref(), mr);
    outs[1] = fromBuffer(Dims(m, n), solRes->y.as_ref(), ValueType::DOUBLE, mr);
}

} // namespace numkit::ode
