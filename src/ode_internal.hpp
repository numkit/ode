#pragma once

#include <numkit/sys/plugin.hpp>

namespace numkit::ode::detail {

void registerEmbeddedOde45(PluginContext &ctx);
void registerEmbeddedOde23(PluginContext &ctx);
void registerEmbeddedOde23s(PluginContext &ctx);
void registerEmbeddedDde23(PluginContext &ctx);
void registerEmbeddedOde15i(PluginContext &ctx);
void registerEmbeddedBvp4c(PluginContext &ctx);

inline void registerEmbeddedMSources(PluginContext &ctx)
{
    registerEmbeddedOde45(ctx);
    registerEmbeddedOde23(ctx);
    registerEmbeddedOde23s(ctx);
    registerEmbeddedDde23(ctx);
    registerEmbeddedOde15i(ctx);
    registerEmbeddedBvp4c(ctx);
}

} // namespace numkit::ode::detail
