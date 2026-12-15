#include "ode_internal.hpp"

#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/ode.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::ode {

namespace detail {

OdeOpts readOpts(const Value &opts, keel::i32 refine_default)
{
    OdeOpts o;
    o.refine = refine_default;
    if (opts.isEmpty() || !opts.isStruct()) return o;
    auto getDouble = [&](const char *name, keel::f64 def) -> keel::f64 {
        if (structs::hasField(opts, name)) {
            const Value &v = structs::field(opts, name);
            if (!v.isEmpty()) return v.toScalar();
        }
        return def;
    };
    o.rel_tol      = getDouble("RelTol", 1e-3);
    o.max_step     = getDouble("MaxStep", keel::Limits<keel::f64>::infinity());
    o.initial_step = getDouble("InitialStep", 0.0);
    if (structs::hasField(opts, "Refine")) {
        const Value &v = structs::field(opts, "Refine");
        if (!v.isEmpty()) {
            const keel::f64 r = v.toScalar();
            o.refine = (r >= 1.0) ? keel::as<keel::i32>(r) : 1;
        }
    }
    if (structs::hasField(opts, "AbsTol")) {
        const Value &v = structs::field(opts, "AbsTol");
        if (!v.isEmpty()) {
            o.abs_tol.resize(v.numel());
            coerce::copyAsDouble(v, o.abs_tol.data());
        }
    }
    if (structs::hasField(opts, "Events")) {
        const Value &v = structs::field(opts, "Events");
        if (!v.isEmpty()) o.events_fn = v;
    }
    if (structs::hasField(opts, "Mass")) {
        const Value &v = structs::field(opts, "Mass");
        if (!v.isEmpty()) o.mass = v;
    }
    o.m_state_dependence.assign("none");
    if (structs::hasField(opts, "MStateDependence")) {
        const Value &v = structs::field(opts, "MStateDependence");
        if (v.isText()) {
            o.m_state_dependence = v.toString();
            o.m_state_dependence.to_ascii_lower_in_place();
        }
    }
    return o;
}

} // namespace detail

namespace {

const char *const kOptionNames[] = {
    "AbsTol", "BDF", "Events", "InitialSlope", "InitialStep",
    "Jacobian", "JPattern", "Mass", "MassSingular", "MaxOrder",
    "MaxStep", "MStateDependence", "MvPattern", "NonNegative",
    "NormControl", "OutputFcn", "OutputSel", "Refine", "RelTol",
    "Stats", "Vectorized",
};
constexpr keel::usize kNumOptions = sizeof(kOptionNames) / sizeof(kOptionNames[0]);

const char *canonicalName(keel::StringRef raw)
{
    const auto hit = argcheck::resolveExactChoice(
        raw, keel::ArrayRef<const char *const>(kOptionNames, kNumOptions));
    return hit ? kOptionNames[*hit] : nullptr;
}

Value defaultStruct(keel::Allocator *mr)
{
    return structs::createWithFields(
        keel::ArrayRef<const char *const>(kOptionNames, kNumOptions), Value::Empty, mr);
}

} // namespace

Value odeset(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    Value out = defaultStruct(mr);
    argcheck::ArgParser parser(args, "odeset", 1u);
    parser.consumeLeadingStructs([&](const Value &src) {
        structs::mergeFields(out, src, keel::ArrayRef<const char *const>(kOptionNames, kNumOptions), false);
    });
    parser.forEachRawNvPair([&](keel::StringRef raw, const Value &val) {
        const char *name = canonicalName(raw);
        if (!name) {
            throw Error(keel::format("odeset: unknown option '{}'", raw),
                        0, 0, "odeset", "", "numkit:odeset:badName");
        }
        structs::fieldMut(out, name) = val;
    }, "badArg", "unpaired");
    return out;
}

Value ddeset(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    return odeset(args, mr);
}

Value bvpset(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    return odeset(args, mr);
}

Value odeget(const Value &opts, const Value &name, const Value &default_v, keel::Allocator *mr)
{
    keel::unused(mr);
    if (opts.isEmpty()) return default_v.isUnset() ? Value::Empty : default_v;
    argcheck::requireStruct(opts, "odeget", "options", 1, "notStruct");
    const keel::StringRef rawRef =
        argcheck::expectedTextScalar(name, 2, "name", "odeget", "mustBeTextScalar");

    if (const Value *v = structs::tryField(opts, rawRef)) {
        return !v->isEmpty() ? *v : (default_v.isUnset() ? Value::Empty : default_v);
    }

    if (rawRef.empty()) {
        throw Error(keel::format("odeget: '{}' is an ambiguous option prefix "
                                 "- use enough characters to be unambiguous.", rawRef),
                    0, 0, "odeget", "", "numkit:odeget:ambiguousName");
    }

    keel::usize hit = 0u;
    const auto status = argcheck::resolvePrefixChoice(
        rawRef, keel::ArrayRef<const char *const>(kOptionNames, kNumOptions), hit);
    if (status == argcheck::PrefixMatchStatus::NoMatch) {
        throw Error(keel::format("odeget: unrecognized option name '{}'.", rawRef),
                    0, 0, "odeget", "", "numkit:odeget:invalidName");
    }
    if (status == argcheck::PrefixMatchStatus::Ambiguous) {
        throw Error(keel::format("odeget: '{}' is an ambiguous option prefix "
                                 "- use enough characters to be unambiguous.", rawRef),
                    0, 0, "odeget", "", "numkit:odeget:ambiguousName");
    }

    if (const Value *v = structs::tryField(opts, kOptionNames[hit])) {
        if (!v->isEmpty()) return *v;
    }
    return default_v.isUnset() ? Value::Empty : default_v;
}

Value ddeget(const Value &opts, const Value &name, const Value &default_v, keel::Allocator *mr)
{
    return odeget(opts, name, default_v, mr);
}

Value bvpget(const Value &opts, const Value &name, const Value &default_v, keel::Allocator *mr)
{
    return odeget(opts, name, default_v, mr);
}

} // namespace numkit::ode
