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
    sys::entryMultiCtx<"ode45",  3u, 4u, 5u, &ode45>(),
    sys::entryMultiCtx<"ode23",  3u, 4u, 5u, &ode23>(),
    sys::entryMultiCtx<"ode15s", 3u, 4u, 5u, &ode15s>(),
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
    detail::registerEmbeddedMSources(ctx);
    ctx.registerHelpTopic("ode", "Ordinary differential equation solvers.",
                          false, keel::ArrayRef<HelpItem>(kOdeHelp));
}

} // namespace numkit::ode
