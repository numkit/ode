#pragma once

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <stem/ode.h>

#include "ode_internal.hpp"
#include <numkit/ode.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode::detail {

inline void readVecDoubles(const Value &v, keel::Array<keel::f64> &out, keel::Allocator *mr)
{
    keel::unused(mr);
    const keel::usize n = v.numel();
    out.resize(n);
    if (n > 0u) numkit::coerce::copyAsDouble(v, out.data());
}

inline void readFixedFlags(const Value &v, keel::usize n, keel::Array<keel::u8> &out,
                           keel::Allocator *alloc)
{
    out.resize(n);
    keel::fill(out.begin(), out.end(), keel::u8{0u});
    if (v.isUnset() || v.isEmpty()) return;
    keel::Array<keel::f64> tmp(v.numel(), alloc);
    numkit::coerce::copyAsDouble(v, tmp.data());
    const keel::usize m = keel::min(n, tmp.size());
    for (keel::usize i = 0u; i < m; ++i) {
        out[i] = (tmp[i] != 0.0) ? keel::u8{1u} : keel::u8{0u};
    }
}

inline void extractIndexRows(const Value &idxVal, keel::usize d,
                             keel::Array<keel::usize> &idxOut, keel::Allocator *alloc)
{
    idxOut.clear();
    if (idxVal.isUnset() || idxVal.isEmpty()) {
        idxOut.resize(d);
        for (keel::usize i = 0u; i < d; ++i) idxOut[i] = i;
        return;
    }
    const keel::usize k = idxVal.numel();
    keel::Array<keel::f64> raw(k, alloc);
    numkit::coerce::copyAsDouble(idxVal, raw.data());
    idxOut.reserve(k);
    for (keel::usize i = 0u; i < k; ++i) {
        const keel::isize row1 = keel::as<keel::isize>(raw[i]);
        if (row1 < 1 || keel::as<keel::usize>(row1) > d) {
            throw Error("deval: component index out of range",
                        0, 0, "deval", "", "numkit:deval:badIndex");
        }
        idxOut.push_back(keel::as<keel::usize>(row1 - 1));
    }
}

inline Value sliceMatRowsToValue(keel::MatRef<keel::f64> sxMxD,
                                 keel::ArrayRef<keel::usize> compIdx,
                                 keel::Allocator *mr)
{
    const keel::usize nt = sxMxD.rows();
    const keel::usize nOut = compIdx.size();
    Value out = Value::matrix(nOut, nt, ValueType::DOUBLE, mr);
    keel::f64 *dst = out.dataMut<keel::f64>();
    for (keel::usize j = 0u; j < nt; ++j) {
        for (keel::usize i = 0u; i < nOut; ++i) {
            dst[j * nOut + i] = sxMxD(j, compIdx[i]);
        }
    }
    return out;
}

inline void buildBvpInitGrid(const Value &x, const Value &yinit, const Value &params,
                             PluginContext *ctx, Value &solOut, keel::Allocator *mr)
{
    const keel::usize m = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xv(m, scratch.allocator());
    if (m > 0u) numkit::coerce::copyAsDouble(x, xv.data());

    const bool hasParams = !params.isUnset() && !params.isEmpty();
    Value Y;
    if (yinit.isFuncHandle() || yinit.isText()) {
        const Value yfn = resolveCallable(yinit, ctx, "bvpinit", mr);
        Value args[2] = {Value::scalar(xv[0], mr), params};
        const keel::usize na = hasParams ? 2u : 1u;
        const Value y0 = ctx->callFunctionHandle(yfn, keel::ArrayRef<Value>(args, na));
        const keel::usize d = y0.numel();
        Y = Value::matrix(d, m, ValueType::DOUBLE, mr);
        if (d > 0u && m > 0u) {
            numkit::coerce::copyAsDouble(y0, Y.dataMut<keel::f64>());
            for (keel::usize k = 1u; k < m; ++k) {
                args[0] = Value::scalar(xv[k], mr);
                const Value yk = ctx->callFunctionHandle(yfn, keel::ArrayRef<Value>(args, na));
                if (yk.numel() != d) {
                    throw Error("bvpinit: yinit returned inconsistent vector length",
                                0, 0, "bvpinit", "", "numkit:bvpinit:badShape");
                }
                numkit::coerce::copyAsDouble(yk, Y.dataMut<keel::f64>() + k * d);
            }
        }
    } else if (yinit.dims().cols() == m && yinit.dims().rows() >= 1u && yinit.numel() > m) {
        const keel::usize d = yinit.dims().rows();
        Y = Value::matrix(d, m, ValueType::DOUBLE, mr);
        numkit::coerce::copyAsDouble(yinit, Y.dataMut<keel::f64>());
    } else {
        const keel::usize d = yinit.numel();
        keel::Array<keel::f64> col(d, scratch.allocator());
        if (d > 0u) numkit::coerce::copyAsDouble(yinit, col.data());
        Y = Value::matrix(d, m, ValueType::DOUBLE, mr);
        for (keel::usize k = 0u; k < m; ++k) {
            if (d > 0u) keel::copy_n(col.data(), d, Y.dataMut<keel::f64>() + k * d);
        }
    }

    solOut = numkit::structs::create(mr);
    numkit::structs::setField(solOut, 0, "x", fromRow(xv.as_ref(), mr));
    numkit::structs::setField(solOut, 0, "y", keel::move(Y));
    numkit::structs::setField(solOut, 0, "solver", Value::fromString("bvpinit", mr));
    if (hasParams) {
        keel::Array<keel::f64> pv(params.numel(), scratch.allocator());
        numkit::coerce::copyAsDouble(params, pv.data());
        numkit::structs::setField(solOut, 0, "parameters", fromCol(pv.as_ref(), mr));
    }
}

inline Value buildBvpResultStruct(const stem::ode::Solution &sol, keel::StringRef solverName,
                                  keel::usize dOrig, keel::usize np, keel::Allocator *mr)
{
    const keel::usize m = sol.num_points();
    const keel::usize dTot = sol.dim;
    Value yFull = transposeColMajorToValue(sol.y.as_ref(), m, dTot, mr);
    Value ypFull = transposeColMajorToValue(sol.yp.as_ref(), m, dTot, mr);

    Value st = numkit::structs::create(mr);
    numkit::structs::setField(st, 0, "solver", Value::fromString(solverName, mr));
    numkit::structs::setField(st, 0, "x", fromRow(sol.t.as_ref(), mr));
    if (np == 0u) {
        numkit::structs::setField(st, 0, "y", keel::move(yFull));
        numkit::structs::setField(st, 0, "yp", keel::move(ypFull));
        return st;
    }
    Value Y = Value::matrix(dOrig, m, ValueType::DOUBLE, mr);
    Value YP = Value::matrix(dOrig, m, ValueType::DOUBLE, mr);
    const keel::f64 *yf = yFull.data<keel::f64>();
    const keel::f64 *ypf = ypFull.data<keel::f64>();
    for (keel::usize k = 0u; k < m; ++k) {
        keel::copy_n(yf + k * dTot, dOrig, Y.dataMut<keel::f64>() + k * dOrig);
        keel::copy_n(ypf + k * dTot, dOrig, YP.dataMut<keel::f64>() + k * dOrig);
    }
    Value P = Value::matrix(np, 1u, ValueType::DOUBLE, mr);
    if (m > 0u) keel::copy_n(yf + (m - 1u) * dTot + dOrig, np, P.dataMut<keel::f64>());
    numkit::structs::setField(st, 0, "y", keel::move(Y));
    numkit::structs::setField(st, 0, "yp", keel::move(YP));
    numkit::structs::setField(st, 0, "parameters", keel::move(P));
    return st;
}

} // namespace numkit::ode::detail
