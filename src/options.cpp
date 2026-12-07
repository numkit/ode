#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/ode.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>

namespace numkit::ode {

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
    return Value::structureWithFields(
        keel::ArrayRef<const char *const>(kOptionNames, kNumOptions), Value::Empty, mr);
}

} // namespace

Value odeset(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    Value out = defaultStruct(mr);
    argcheck::ArgParser parser(args, "odeset", 1u);
    parser.consumeLeadingStructs([&](const Value &src) {
        out.mergeStructFields(
            src, keel::ArrayRef<const char *const>(kOptionNames, kNumOptions), false);
    });
    parser.forEachRawNvPair([&](keel::StringRef raw, const Value &val) {
        const char *name = canonicalName(raw);
        if (!name) {
            throw Error(keel::format("odeset: unknown option '{}'", raw),
                        0, 0, "odeset", "", "numkit:odeset:badName");
        }
        out.field(name) = val;
    }, "badArg", "unpaired");
    return out;
}

Value odeget(const Value &opts, const Value &name, const Value &default_v, keel::Allocator *mr)
{
    (void)mr;
    if (opts.isEmpty()) return default_v.isUnset() ? Value::Empty : default_v;
    argcheck::requireStruct(opts, "odeget", "options", 1, "notStruct");
    const keel::StringRef rawRef =
        argcheck::expectedTextScalar(name, 2, "name", "odeget", "mustBeTextScalar");

    if (const Value *v = opts.tryField(rawRef)) {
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

    if (const Value *v = opts.tryField(kOptionNames[hit])) {
        if (!v->isEmpty()) return *v;
    }
    return default_v.isUnset() ? Value::Empty : default_v;
}

} // namespace numkit::ode
