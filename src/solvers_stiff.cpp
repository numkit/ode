#include "ode_internal.hpp"

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/static_array.h>
#include <keel/vmath.h>
#include <stem/ode.h>

#include <numkit/ode.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode {

namespace detail {

void runOdeComplex(StemOdeSolverFn solver_fn, keel::StringRef solver,
                   FnHandle rhs, keel::ArrayRef<keel::f64> ts,
                   const Value &y0, keel::f64 rel_tol,
                   keel::ArrayRef<keel::f64> abs_tol,
                   keel::f64 max_step, keel::f64 initial_step, keel::i32 refine,
                   const Value &events_fn, PluginContext *ctx,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::usize d = y0.numel();
    keel::Array<keel::c64> c_scratch(d, mr);
    keel::Array<keel::f64> y_init(2u * d, mr);
    if (d > 0u) {
        coerce::copyAsComplex(y0, c_scratch.data());
        keel::vmath::unpack_complex<keel::f64>(
            c_scratch.data(), y_init.data(), y_init.data() + d, d);
    }

    keel::Array<keel::f64> abs_tol_2d(0u, mr);
    stem::ode::Options kopts;
    kopts.rel_tol = rel_tol;
    if (abs_tol.size() == d && d > 1u) {
        abs_tol_2d.resize(2u * d);
        keel::mem_copy(abs_tol_2d.data(), abs_tol.data(), d * sizeof(keel::f64));
        keel::mem_copy(abs_tol_2d.data() + d, abs_tol.data(), d * sizeof(keel::f64));
        kopts.abs_tol = abs_tol_2d.as_ref();
    } else {
        kopts.abs_tol = abs_tol;
    }
    kopts.max_step = max_step;
    kopts.initial_step = initial_step;
    kopts.refine = refine;
    kopts.max_steps = 100000;
    kopts.max_consecutive_failures = 10;

    auto packComplexCol = [&](keel::ArrayRef<keel::f64> y) -> Value {
        Value yv = createComplexMatrixUninit(d, 1u, mr);
        if (d > 0u) {
            keel::vmath::pack_complex<keel::f64>(
                y.data(), y.data() + d, yv.dataMut<keel::c64>(), d);
        }
        return yv;
    };

    auto events_bridge = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                             stem::ode::EventSink &sink) -> bool {
        fillEventSink(solver, events_fn, t, packComplexCol(y), ctx, sink, mr);
        return true;
    };
    if (!events_fn.isEmpty()) {
        kopts.events = events_bridge;
    }

    auto rhs_bridge = [&](keel::f64 t, keel::ArrayRef<keel::f64> y,
                          keel::MutArrayRef<keel::f64> dydt) -> bool {
        Value tv = Value::scalar(t, mr);
        Value yv = packComplexCol(y);
        keel::StaticArray<Value, 2> args_buf{tv, yv};
        Value out_buf;
        rhs(keel::ArrayRef<Value>(args_buf.data(), 2), keel::MutArrayRef<Value>(&out_buf, 1), mr);
        if (out_buf.numel() != d) {
            throw Error(keel::format("{}: RHS returned {} values but expected {}",
                                     solver, out_buf.numel(), d),
                        0, 0, solver, "", keel::format("numkit:{}:badRhsSize", solver));
        }
        if (d > 0u) {
            coerce::copyAsComplex(out_buf, c_scratch.data());
            keel::vmath::unpack_complex<keel::f64>(
                c_scratch.data(), dydt.data(), dydt.data() + d, d);
        }
        return true;
    };

    auto solRes = solver_fn(rhs_bridge, ts, y_init.as_ref(), kopts, mr);
    if (!solRes.is_ok()) {
        throwSolverError(solver, solRes.error().code, kopts.max_steps);
    }

    const stem::ode::Solution &sol = *solRes;
    if (outs.empty()) return;
    if (outs.size() == 1u) {
        outs[0] = makeOdeSolStruct(sol, solver, mr);
        return;
    }
    const keel::usize m = sol.num_points();
    Value t_val = fromCol(sol.t.as_ref(), mr);
    Value y_val = createComplexMatrixUninit(m, d, mr);
    if (m * d > 0u) {
        keel::vmath::pack_complex<keel::f64>(
            sol.y.data(), sol.y.data() + m * d, y_val.dataMut<keel::c64>(), m * d);
    }
    outs[0] = keel::move(t_val);
    if (outs.size() >= 2u) outs[1] = keel::move(y_val);
    if (outs.size() >= 3u) {
        const keel::usize me = sol.te.size();
        outs[2] = (me == 0u) ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
                             : fromCol(sol.te.as_ref(), mr);
        if (outs.size() >= 4u) {
            Value ye_val = createComplexMatrix(me, d, mr);
            if (me * d > 0u) {
                keel::vmath::pack_complex<keel::f64>(
                    sol.ye.data(), sol.ye.data() + me * d, ye_val.dataMut<keel::c64>(), me * d);
            }
            outs[3] = keel::move(ye_val);
        }
        if (outs.size() >= 5u) {
            outs[4] = (me == 0u) ? Value::matrix(0u, 1u, ValueType::DOUBLE, mr)
                                 : fromCol(sol.ie.as_ref(), mr);
        }
    }
}

} // namespace detail

void ode23(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode23, "ode23", 1, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode23(const Value &rhs, const Value &tspan, const Value &y0, const Value &opts,
           PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtx(&stem::ode::ode23, "ode23", 1, rhs, tspan, y0, opts, ctx, outs, mr);
}

void ode15s(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode15s, "ode15s", 1, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode15s(const Value &rhs, const Value &tspan, const Value &y0, const Value &opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtx(&stem::ode::ode15s, "ode15s", 1, rhs, tspan, y0, opts, ctx, outs, mr);
}

} // namespace numkit::ode
