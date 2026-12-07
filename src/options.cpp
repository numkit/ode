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
    for (keel::usize i = 0; i < kNumOptions; ++i) {
        if (raw.equals_ignore_ascii_case(kOptionNames[i])) return kOptionNames[i];
    }
    return nullptr;
}

Value defaultStruct(keel::Allocator *mr)
{
    Value s = Value::structure(mr);
    for (keel::usize i = 0; i < kNumOptions; ++i) s.field(kOptionNames[i]) = Value::Empty;
    return s;
}

} // namespace

Value odeset(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    Value out = defaultStruct(mr);
    argcheck::ArgParser parser(args, "odeset", 1u);
    parser.consumeLeadingStructs([&](const Value &src) {
        for (keel::usize k = 0; k < kNumOptions; ++k) {
            const char *name = kOptionNames[k];
            if (src.hasField(name))
                out.field(name) = src.field(name);
        }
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
    if (!opts.isStruct()) {
        throw Error(keel::format("odeget: input 1 (options) must be an options struct "
                                 "created by odeset (got a {} array).",
                                 mtypeName(opts.type())),
                    0, 0, "odeget", "", "numkit:odeget:notStruct");
    }
    if (!(name.isChar() || (name.isString() && name.numel() == 1))) {
        throw Error("odeget: input 2 (name) must be a character vector or string scalar.",
                    0, 0, "odeget", "", "numkit:odeget:mustBeTextScalar");
    }

    const keel::String raw = name.toString();
    if (opts.hasField(raw.c_str())) {
        const Value &v = opts.field(raw.c_str());
        return !v.isEmpty() ? v : (default_v.isUnset() ? Value::Empty : default_v);
    }

    const char *canon = nullptr;
    keel::i32 matches = 0;
    if (raw.empty()) {
        matches = keel::as<keel::i32>(kNumOptions);
    } else {
        const keel::StringRef rawRef = raw.as_ref();
        for (keel::usize i = 0; i < kNumOptions; ++i) {
            const keel::StringRef optRef(kOptionNames[i]);
            if (optRef.size() >= rawRef.size() &&
                optRef.substr(0, rawRef.size()).equals_ignore_ascii_case(rawRef)) {
                ++matches;
                canon = kOptionNames[i];
            }
        }
    }
    if (matches == 0) {
        throw Error(keel::format("odeget: unrecognized option name '{}'.", raw),
                    0, 0, "odeget", "", "numkit:odeget:invalidName");
    }
    if (matches > 1) {
        throw Error(keel::format("odeget: '{}' is an ambiguous option prefix "
                                 "- use enough characters to be unambiguous.", raw),
                    0, 0, "odeget", "", "numkit:odeget:ambiguousName");
    }

    if (opts.hasField(canon)) {
        const Value &v = opts.field(canon);
        if (!v.isEmpty()) return v;
    }
    return default_v.isUnset() ? Value::Empty : default_v;
}

} // namespace numkit::ode
