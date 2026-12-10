#pragma once

#include <keel/error.h>
#include <stem/ode.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/fn_handle.hpp>

namespace numkit::ode::detail {

struct OdeOpts {
    keel::f64              rel_tol      = 1e-3;
    keel::Array<keel::f64> abs_tol      = keel::Array<keel::f64>(1, 1e-6, nullptr);
    keel::f64              max_step     = keel::Limits<keel::f64>::infinity();
    keel::f64              initial_step = 0.0;
    keel::i32              refine       = 4;
    Value                  events_fn    = Value();
};

OdeOpts readOpts(const Value &opts, keel::i32 refine_default);

using StemOdeSolverFn = keel::Result<stem::ode::Solution> (*)(
    stem::ode::RhsFn, keel::ArrayRef<keel::f64>,
    keel::ArrayRef<keel::f64>, const stem::ode::Options &,
    keel::Allocator *);

void fillEventSink(const char *solver, const Value &events_fn,
                   keel::f64 t, const Value &yv, PluginContext *ctx,
                   stem::ode::EventSink &sink, keel::Allocator *mr);

[[noreturn]] void throwSolverError(const char *solver, keel::ErrorCode code,
                                   keel::i32 max_steps);

void runOdeComplex(StemOdeSolverFn solver_fn, const char *solver,
                   FnHandle rhs, keel::ArrayRef<keel::f64> ts,
                   const Value &y0, keel::f64 rel_tol,
                   keel::ArrayRef<keel::f64> abs_tol,
                   keel::f64 max_step, keel::f64 initial_step, keel::i32 refine,
                   const Value &events_fn, PluginContext *ctx,
                   keel::MutArrayRef<Value> outs, keel::Allocator *mr);

void runOde(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
            FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr);

void runOdeCtx(StemOdeSolverFn solver_fn, const char *solver, keel::i32 refine_default,
               const Value &rhs, const Value &tspan, const Value &y0, const Value &opts,
               PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr);

void registerEmbeddedOde23s(PluginContext &ctx);
void registerEmbeddedDde23(PluginContext &ctx);
void registerEmbeddedOde15i(PluginContext &ctx);
void registerEmbeddedBvp4c(PluginContext &ctx);

inline void registerEmbeddedMSources(PluginContext &ctx)
{
    registerEmbeddedOde23s(ctx);
    registerEmbeddedDde23(ctx);
    registerEmbeddedOde15i(ctx);
    registerEmbeddedBvp4c(ctx);
}

} // namespace numkit::ode::detail
