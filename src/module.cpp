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
    sys::entryMultiCtx<"ode45", 3u, 4u, 2u, &ode45>(),
    sys::entryMultiCtx<"ode23", 3u, 4u, 2u, &ode23>(),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions(keel::ArrayRef<BuiltinEntry>(kOdeBuiltins, sizeof(kOdeBuiltins) / sizeof(kOdeBuiltins[0])));
    detail::registerEmbeddedMSources(ctx);
}

} // namespace numkit::ode
