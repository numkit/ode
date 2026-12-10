#include "ode_internal.hpp"

#include <stem/ode.h>
#include <numkit/ode.hpp>

namespace numkit::ode {

void ode23s(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode23s, "ode23s", 1, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode23s(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtxOpts(&stem::ode::ode23s, "ode23s", 1, rhs, tspan, y0, opts, ctx, outs, mr);
}

void ode23t(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode23t, "ode23t", 1, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode23t(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtxOpts(&stem::ode::ode23t, "ode23t", 1, rhs, tspan, y0, opts, ctx, outs, mr);
}

void ode23tb(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode23tb, "ode23tb", 1, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode23tb(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts,
             PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtxOpts(&stem::ode::ode23tb, "ode23tb", 1, rhs, tspan, y0, opts, ctx, outs, mr);
}

void ode113(FnHandle rhs, const Value &tspan, const Value &y0, const Value &opts,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOde(&stem::ode::ode113, "ode113", 1, rhs, tspan, y0, opts, nullptr, outs, mr);
}

void ode113(const Value &rhs, const Value &tspan, const Value &y0, keel::ArrayRef<Value> opts,
            PluginContext *ctx, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    detail::runOdeCtxOpts(&stem::ode::ode113, "ode113", 1, rhs, tspan, y0, opts, ctx, outs, mr);
}

} // namespace numkit::ode
