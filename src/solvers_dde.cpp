#include "ode_solvers_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <stem/ode.h>
#include <numkit/ode.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode {

Value dde23(const Value &ddefun, const Value &lagsVal, const Value &history,
            const Value &tspan, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::Allocator *mr)
{
    PluginContext::requireContext(ctx, "dde23", mr);
    const Value fn = detail::resolveCallable(ddefun, ctx, "dde23", mr);
    argcheck::requireNumericOrLogical(lagsVal, "dde23", "lags", 2, argcheck::Attr::Real);
    argcheck::requireNumericOrLogical(tspan, "dde23", "tspan", 4, argcheck::Attr::Real | argcheck::Attr::Nonempty);

    const Value optVal = (!opts.empty()) ? opts[0] : Value();
    const keel::ArrayRef<Value> extra = (opts.size() > 1u) ? opts.slice(1u) : keel::ArrayRef<Value>{};
    const detail::OdeOpts o = detail::readOpts(optVal, 1);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> lags(sa), ts(sa);
    detail::readVecDoubles(lagsVal, lags, sa);
    detail::readVecDoubles(tspan, ts, sa);

    const keel::f64 t0 = ts.front();
    auto evalHist = [&](keel::f64 t, keel::MutArrayRef<keel::f64> yOut) -> bool {
        Value hVal;
        if (history.isFuncHandle() || history.isText()) {
            const Value hfn = detail::resolveCallable(history, ctx, "dde23", mr);
            keel::Array<Value> ha(sa);
            ha.reserve(1u + extra.size());
            ha.push_back(Value::scalar(t, mr));
            ha.append(extra);
            hVal = ctx->callFunctionHandle(hfn, ha.as_ref());
        } else if (history.isStruct()) {
            hVal = deval(history, Value::scalar(t, mr), Value(), mr);
        } else {
            hVal = history;
        }
        if ((!hVal.isNumeric() && !hVal.isLogical()) || hVal.numel() != yOut.size()) return false;
        coerce::copyAsDouble(hVal, yOut.data());
        return true;
    };

    keel::usize dim = 0u;
    if (history.isFuncHandle() || history.isText()) {
        const Value hfn = detail::resolveCallable(history, ctx, "dde23", mr);
        keel::Array<Value> ha(sa);
        ha.reserve(1u + extra.size());
        ha.push_back(Value::scalar(t0, mr));
        ha.append(extra);
        dim = ctx->callFunctionHandle(hfn, ha.as_ref()).numel();
    } else if (history.isStruct()) {
        const Value *ypPtr = structs::tryField(history, "y");
        dim = ypPtr ? ypPtr->dims().rows() : 0u;
    } else {
        argcheck::requireNumericOrLogical(history, "dde23", "history", 3, argcheck::Attr::Real | argcheck::Attr::Nonempty);
        dim = history.numel();
    }
    if (dim == 0u) {
        throw Error("dde23: history state must be non-empty", 0, 0, "dde23", "", "numkit:dde23:badHistory");
    }

    stem::ode::Options kopts;
    kopts.rel_tol = o.rel_tol;
    kopts.abs_tol = keel::ArrayRef<keel::f64>(o.abs_tol.data(), o.abs_tol.size());
    kopts.max_step = o.max_step;
    kopts.initial_step = o.initial_step;
    kopts.max_steps = 100000;
    kopts.max_consecutive_failures = 25;

    auto ddeFn = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                     keel::MatRef<keel::f64> zLags, keel::MutArrayRef<keel::f64> dydt) -> bool {
        Value zVal = Value::matrix(zLags.rows(), zLags.cols(), ValueType::DOUBLE, mr);
        if (!zLags.empty()) keel::copy_n(zLags.data(), zLags.size(), zVal.dataMut<keel::f64>());
        keel::Array<Value> a(sa);
        a.reserve(3u + extra.size());
        a.push_back(Value::scalar(t, mr));
        a.push_back(fromCol(y, mr));
        a.push_back(keel::move(zVal));
        a.append(extra);
        const Value r = ctx->callFunctionHandle(fn, a.as_ref());
        if ((!r.isNumeric() && !r.isLogical()) || r.numel() != dydt.size()) return false;
        coerce::copyAsDouble(r, dydt.data());
        return true;
    };

    const auto solRes = stem::ode::dde23(
        ddeFn, lags.as_ref(), evalHist, ts.as_ref(), dim, kopts, sa);
    if (!solRes.is_ok()) {
        detail::throwSolverError("dde23", solRes.error().code, kopts.max_steps);
    }
    Value sol = detail::makeOdeSolStruct(*solRes, "dde23", mr);
    structs::setField(sol, 0, "history", history);
    return sol;
}

void deval(const Value &solArg, const Value &tintArg, const Value &idxVal,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const bool swapped = !solArg.isStruct() && tintArg.isStruct();
    const Value &sol = swapped ? tintArg : solArg;
    const Value &tint = swapped ? solArg : tintArg;
    if (!sol.isStruct()) {
        throw Error("deval: first argument must be an ODE/BVP/DDE solution structure",
                    0, 0, "deval", "", "numkit:deval:notStruct");
    }
    const Value *xPtr = structs::tryField(sol, "x");
    const Value *yPtr = structs::tryField(sol, "y");
    const Value *ypPtr = structs::tryField(sol, "yp");
    if (!xPtr || !yPtr || !ypPtr) {
        throw Error("deval: solution structure must contain fields x, y, and yp",
                    0, 0, "deval", "", "numkit:deval:badStruct");
    }

    const keel::usize npts = xPtr->numel();
    const keel::usize d = yPtr->dims().rows();
    const keel::usize nt = tint.numel();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> solX(sa), solYCol(sa), solYpCol(sa), tq(sa);
    detail::readVecDoubles(*xPtr, solX, sa);
    detail::readVecDoubles(tint, tq, sa);
    if (!solX.empty() && !tq.empty()) {
        const auto [minIt, maxIt] = keel::minmax_element(solX.begin(), solX.end());
        const keel::f64 tLo = *minIt, tHi = *maxIt;
        const keel::f64 slack = 1e-12 * keel::max(1.0, keel::abs(tHi - tLo));
        const bool outOfBounds = keel::any_of(tq.as_ref(), [&](keel::f64 q) noexcept {
            return !keel::is_finite(q) || q < tLo - slack || q > tHi + slack;
        });
        if (outOfBounds) {
            throw Error("deval: query points must lie within solution interval [t0, tend]",
                        0, 0, "deval", "", "numkit:deval:outsideRange");
        }
    }
    detail::transposeValueToColMajorMat(*yPtr, d, npts, sa, solYCol);
    detail::transposeValueToColMajorMat(*ypPtr, d, npts, sa, solYpCol);

    keel::Array<keel::f64> sxBuf(nt * d, sa), spxBuf(nt * d, sa);
    keel::MutMatRef<keel::f64> spxView = (outs.size() >= 2u)
        ? keel::MutMatRef<keel::f64>(spxBuf.as_mut_ref(), nt, d)
        : keel::MutMatRef<keel::f64>{};
    const keel::Error err = stem::ode::deval(
        solX.as_ref(),
        keel::MatRef<keel::f64>(solYCol.as_ref(), npts, d),
        keel::MatRef<keel::f64>(solYpCol.as_ref(), npts, d),
        tq.as_ref(),
        keel::MutMatRef<keel::f64>(sxBuf.as_mut_ref(), nt, d),
        spxView,
        sa);
    if (!err.is_ok()) {
        throw Error("deval: failed to interpolate solution", 0, 0, "deval", "", "numkit:deval:failed");
    }

    keel::Array<keel::usize> compIdx(sa);
    detail::extractIndexRows(idxVal, d, compIdx, sa);
    if (!outs.empty()) {
        outs[0] = detail::sliceMatRowsToValue(
            keel::MatRef<keel::f64>(sxBuf.as_ref(), nt, d), compIdx.as_ref(), mr);
    }
    if (outs.size() >= 2u) {
        outs[1] = detail::sliceMatRowsToValue(
            keel::MatRef<keel::f64>(spxBuf.as_ref(), nt, d), compIdx.as_ref(), mr);
    }
}

} // namespace numkit::ode
