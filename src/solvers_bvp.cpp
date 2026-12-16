#include "ode_solvers_internal.hpp"

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/ref.h>
#include <stem/ode.h>
#include <numkit/ode.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode {

namespace {

Value solveBvpCore(bool isBvp5c, const Value &odefun, const Value &bcfun,
                   const Value &solinit, keel::ArrayRef<Value> opts,
                   PluginContext *ctx, keel::Allocator *mr)
{
    const keel::StringRef who = isBvp5c ? keel::StringRef("bvp5c") : keel::StringRef("bvp4c");
    PluginContext::requireContext(ctx, who, mr);
    const Value odeFnVal = detail::resolveCallable(odefun, ctx, who, mr);
    const Value bcFnVal = detail::resolveCallable(bcfun, ctx, who, mr);
    if (!solinit.isStruct()) {
        throw Error(keel::format("{}: solinit must be a struct from bvpinit", who),
                    0, 0, who, "", keel::format("numkit:{}:badInit", who));
    }

    const Value *xPtr = structs::tryField(solinit, "x");
    const Value *yPtr = structs::tryField(solinit, "y");
    if (!xPtr || !yPtr) {
        throw Error(keel::format("{}: solinit must have fields x and y", who),
                    0, 0, who, "", keel::format("numkit:{}:badInit", who));
    }

    const Value optVal = (!opts.empty()) ? opts[0] : Value();
    const keel::ArrayRef<Value> extra = (opts.size() > 1u) ? opts.slice(1u) : keel::ArrayRef<Value>{};
    const detail::OdeOpts o = detail::readOpts(optVal, 1);

    const Value *pPtr = structs::tryField(solinit, "parameters");
    const bool hasParams = (pPtr != nullptr && !pPtr->isEmpty());
    const keel::usize np = hasParams ? pPtr->numel() : 0u;
    const keel::usize nMesh = xPtr->numel();
    const keel::usize d = yPtr->dims().rows();
    const keel::usize dTot = d + np;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Allocator *sa = scratch.allocator();
    keel::Array<keel::f64> xInit(sa), yOrigCol(sa), yAugInit(nMesh * dTot, sa), pInit(np, sa);
    detail::readVecDoubles(*xPtr, xInit, sa);
    detail::transposeValueToColMajorMat(*yPtr, d, nMesh, sa, yOrigCol);
    if (np > 0u) coerce::copyAsDouble(*pPtr, pInit.data());
    keel::copy_n(yOrigCol.data(), nMesh * d, yAugInit.data());

    if (np > 0u) {
        keel::Array<keel::f64> pAug(nMesh * np, sa);
        keel::iota(pAug.as_mut_ref(), 0.0);
        keel::transform(pAug.as_ref(), [&](keel::f64 idx) {
            return pInit[keel::as<keel::usize>(idx) / nMesh];
        }, keel::MutArrayRef<keel::f64>(yAugInit.data() + nMesh * d, nMesh * np));
    }

    auto rhs = [&](keel::f64 x, keel::ArrayRef<keel::f64> yAug,
                   keel::MutArrayRef<keel::f64> dydx) -> bool {
        keel::Array<Value> a(sa);
        a.reserve((hasParams ? 3u : 2u) + extra.size());
        a.push_back(Value::scalar(x, mr));
        a.push_back(fromCol(yAug.slice(0u, d), mr));
        if (hasParams) a.push_back(fromCol(yAug.slice(d, np), mr));
        a.append(extra);
        const Value r = ctx->callFunctionHandle(odeFnVal, a.as_ref());
        if ((!r.isNumeric() && !r.isLogical()) || r.numel() != d) return false;
        coerce::copyAsDouble(r, dydx.data());
        if (np > 0u) keel::fill(dydx.begin() + d, dydx.end(), 0.0);
        return true;
    };

    auto bc = [&](keel::ArrayRef<keel::f64> yaAug, keel::ArrayRef<keel::f64> ybAug,
                  keel::MutArrayRef<keel::f64> resOut) -> bool {
        keel::Array<Value> a(sa);
        a.reserve((hasParams ? 3u : 2u) + extra.size());
        a.push_back(fromCol(yaAug.slice(0u, d), mr));
        a.push_back(fromCol(ybAug.slice(0u, d), mr));
        if (hasParams) a.push_back(fromCol(yaAug.slice(d, np), mr));
        a.append(extra);
        const Value r = ctx->callFunctionHandle(bcFnVal, a.as_ref());
        if ((!r.isNumeric() && !r.isLogical()) || r.numel() != dTot) return false;
        coerce::copyAsDouble(r, resOut.data());
        return true;
    };

    const keel::f64 absTolScalar = o.abs_tol.empty() ? 1e-6 : o.abs_tol[0];
    const auto solRes = isBvp5c
        ? stem::ode::bvp5c(rhs, bc, xInit.as_ref(), keel::MatRef<keel::f64>(yAugInit.as_ref(), nMesh, dTot),
                           o.rel_tol, absTolScalar, 1000, sa)
        : stem::ode::bvp4c(rhs, bc, xInit.as_ref(), keel::MatRef<keel::f64>(yAugInit.as_ref(), nMesh, dTot),
                           o.rel_tol, absTolScalar, 1000, sa);
    if (!solRes.is_ok()) {
        throw Error(keel::format("{}: failed to solve boundary value problem", who),
                    0, 0, who, "", keel::format("numkit:{}:failed", who));
    }
    return detail::buildBvpResultStruct(*solRes, who, d, np, mr);
}

} // namespace

Value bvpinit(const Value &x, const Value &yinit, const Value &params,
              PluginContext *ctx, keel::Allocator *mr)
{
    argcheck::requireNumericOrLogical(x, "bvpinit", "x", 1, argcheck::Attr::Real | argcheck::Attr::Nonempty);
    Value solOut;
    detail::buildBvpInitGrid(x, yinit, params, ctx, solOut, mr);
    return solOut;
}

Value bvp4c(const Value &odefun, const Value &bcfun, const Value &solinit,
            keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    return solveBvpCore(false, odefun, bcfun, solinit, opts, ctx, mr);
}

Value bvp5c(const Value &odefun, const Value &bcfun, const Value &solinit,
            keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    return solveBvpCore(true, odefun, bcfun, solinit, opts, ctx, mr);
}

} // namespace numkit::ode
