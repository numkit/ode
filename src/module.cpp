#include "ode_internal.hpp"

#include <keel/core.h>

#include <numkit/ode.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::ode {

namespace {

constexpr BuiltinEntry kOdeBuiltins[] = {
    sys::entry<"odeset", &odeset, 0u, 1u>(),
    sys::entry<"odeget", &odeget, 2u, 1u>(),
    sys::entry<"ddeset", &ddeset, 0u, 1u>(),
    sys::entry<"ddeget", &ddeget, 2u, 1u>(),
    sys::entry<"bvpset", &bvpset, 0u, 1u>(),
    sys::entry<"bvpget", &bvpget, 2u, 1u>(),
    sys::entryMultiCtx<"ode45",  3u, 4u, 5u, &ode45>(),
    sys::entryMultiCtx<"ode23",  3u, 4u, 5u, &ode23>(),
    sys::entryMultiCtx<"ode15s", 3u, 4u, 5u, &ode15s>(),
    sys::entryMultiOptsCtx<"ode23s",  3u, 3u, 5u, static_cast<void (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&ode23s)>(),
    sys::entryMultiOptsCtx<"ode23t",  3u, 3u, 5u, static_cast<void (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&ode23t)>(),
    sys::entryMultiOptsCtx<"ode23tb", 3u, 3u, 5u, static_cast<void (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&ode23tb)>(),
    sys::entryMultiOptsCtx<"ode113",  3u, 3u, 5u, static_cast<void (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&ode113)>(),
    sys::entryMultiOptsCtx<"decic",  6u, 6u, 3u, static_cast<void (*)(const Value &, const Value &, const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&decic)>(),
    sys::entryMultiOptsCtx<"ode15i", 4u, 4u, 2u, static_cast<void (*)(const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::MutArrayRef<Value>, keel::Allocator *)>(&ode15i)>(),
    sys::entryOptsCtx<"dde23", 4u, 4u, static_cast<Value (*)(const Value &, const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&dde23)>(),
    sys::entryMulti<"deval", 2u, 3u, 2u, static_cast<void (*)(const Value &, const Value &, const Value &, keel::MutArrayRef<Value>, keel::Allocator *)>(&deval)>(),
    sys::entryNCtx<"bvpinit", 2u, 3u, &bvpinit>(),
    sys::entryOptsCtx<"bvp4c", 3u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&bvp4c)>(),
    sys::entryOptsCtx<"bvp5c", 3u, 3u, static_cast<Value (*)(const Value &, const Value &, const Value &, keel::ArrayRef<Value>, PluginContext *, keel::Allocator *)>(&bvp5c)>(),
};

constexpr HelpItem kOdeHelp[] = {
    {"ode45",  "[T, Y] = ode45(ODEFUN, TSPAN, Y0, [OPTIONS])", "Solve nonstiff ODEs (Dormand-Prince RK45)"},
    {"ode23",  "[T, Y] = ode23(ODEFUN, TSPAN, Y0, [OPTIONS])", "Solve nonstiff ODEs (Bogacki-Shampine RK23)"},
    {"ode15s", "[T, Y] = ode15s(ODEFUN, TSPAN, Y0, [OPTIONS])", "Solve stiff ODEs (variable-order NDF 1-5)"},
    {"odeset", "OPTIONS = odeset('Name', Value, ...)", "Create or modify ODE solver options struct"},
    {"odeget", "VAL = odeget(OPTIONS, 'Name')", "Extract ODE solver option"},
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kOdeBuiltins, sizeof(kOdeBuiltins) / sizeof(kOdeBuiltins[0])));
    ctx.registerHelpTopic("ode", "Ordinary differential equation solvers.",
                          false, keel::ArrayRef<HelpItem>(kOdeHelp));
}

} // namespace numkit::ode
