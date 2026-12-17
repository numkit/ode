#include <cmath>

#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/array.h>

#include <numkit/ode.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>

namespace {

using namespace numkit;

struct MockOdeContext final : PluginContext {
    struct Rec { keel::String name; BuiltinFn fn; };
    keel::Array<Rec> funcs;

    keel::Allocator *allocator() const noexcept override { return nullptr; }
    void registerFunction(keel::StringRef, keel::StringRef, BuiltinFn) override {}
    void registerFunction(keel::StringRef name, BuiltinFn fn) override {
        funcs.push_back(Rec{keel::String(name), fn});
    }
    void registerHostCallback(keel::StringRef, keel::StringRef, HostCallbackFn,
                              OpaqueFnPtr, void *) override {}
    sys::RngContext &rng() override { throw Error("unused", 0, 0, "mock", "", "numkit:mock:unused"); }
    FsContext::ResolvedPath resolvePath(keel::StringRef) const override { return {}; }

    Value callFunctionHandle(const Value &handle, keel::ArrayRef<Value> args, Environment *) override {
        if (!handle.isString() && !handle.isChar()) {
            throw Error("mock: bad handle", 0, 0, "ode45", "", "numkit:ode:badHandle");
        }
        const keel::f64 t = args[0].toScalar();
        const keel::f64 y = args[1].toScalar();
        (void)t;
        return Value::scalar(-2.0 * y);
    }

    const Rec *findFn(const char *n) const {
        for (keel::usize i = 0; i < funcs.size(); ++i) {
            if (funcs[i].name == n) return &funcs[i];
        }
        return nullptr;
    }
};

TEST(OdeCppApi, OdesetAndOdegetRoundTrip)
{
    Value args[4] = {
        Value::fromString("reltol"), Value::scalar(1e-6),
        Value::fromString("abstol"), Value::scalar(1e-9),
    };
    Value opts = ode::odeset(keel::ArrayRef<Value>(args, 4));
    ASSERT_TRUE(opts.isStruct());

    EXPECT_NEAR(ode::odeget(opts, Value::fromString("RelTol")).toScalar(), 1e-6, 1e-15);
    EXPECT_NEAR(ode::odeget(opts, Value::fromString("Abs")).toScalar(), 1e-9, 1e-15);
    EXPECT_NEAR(ode::odeget(opts, Value::fromString("MaxStep"), Value::scalar(0.25)).toScalar(), 0.25, 1e-15);
    EXPECT_TRUE(ode::odeget(Value::Empty, Value::fromString("RelTol"), Value::Empty).isEmpty());
    EXPECT_THROW(keel::discard(ode::odeget(opts, Value::fromString("Max"))), Error); // ambiguous MaxOrder/MaxStep
    EXPECT_THROW(keel::discard(ode::odeget(opts, Value::fromString("bogus"))), Error);
}

TEST(OdeCppApi, Ode45ExponentialDecayFnHandle)
{
    auto rhs = [](keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
        outs[0] = Value::scalar(-0.5 * args[1].toScalar(), mr);
    };
    Value tspan = Value::matrix(1, 2, ValueType::DOUBLE);
    tspan.dataMut<keel::f64>()[0] = 0.0;
    tspan.dataMut<keel::f64>()[1] = 2.0;
    Value y0 = Value::scalar(3.0);

    Value optArgs[2] = { Value::fromString("RelTol"), Value::scalar(1e-8) };
    Value opts = ode::odeset(keel::ArrayRef<Value>(optArgs, 2));

    auto [t, y] = ode::ode45(rhs, tspan, y0, opts);
    ASSERT_GT(t.numel(), 2u);
    EXPECT_EQ(y.dims().rows(), t.numel());
    EXPECT_EQ(y.dims().cols(), 1u);
    const keel::f64 yEnd = y.data<keel::f64>()[y.numel() - 1u];
    EXPECT_NEAR(yEnd, 3.0 * std::exp(-1.0), 1e-6);
}

TEST(OdeCppApi, Ode23HarmonicOscillatorFnHandle)
{
    auto rhs = [](keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr) {
        const keel::f64 *yv = args[1].data<keel::f64>();
        Value out = Value::matrix(2, 1, ValueType::DOUBLE, mr);
        out.dataMut<keel::f64>()[0] = yv[1];
        out.dataMut<keel::f64>()[1] = -yv[0];
        outs[0] = keel::move(out);
    };
    Value tspan = Value::matrix(1, 2, ValueType::DOUBLE);
    tspan.dataMut<keel::f64>()[0] = 0.0;
    tspan.dataMut<keel::f64>()[1] = 1.0;
    Value y0 = Value::matrix(2, 1, ValueType::DOUBLE);
    y0.dataMut<keel::f64>()[0] = 1.0;
    y0.dataMut<keel::f64>()[1] = 0.0;

    Value optArgs[2] = { Value::fromString("RelTol"), Value::scalar(1e-6) };
    Value opts = ode::odeset(keel::ArrayRef<Value>(optArgs, 2));

    auto [t, y] = ode::ode23(rhs, tspan, y0, opts);
    const keel::usize m = t.numel();
    ASSERT_GT(m, 2u);
    EXPECT_EQ(y.dims().rows(), m);
    EXPECT_EQ(y.dims().cols(), 2u);
    EXPECT_NEAR(y.data<keel::f64>()[m - 1u], std::cos(1.0), 1e-4);
    EXPECT_NEAR(y.data<keel::f64>()[2u * m - 1u], -std::sin(1.0), 1e-4);
}

TEST(OdeCppApi, InstallAndPluginContextDispatch)
{
    MockOdeContext ctx;
    ode::install(ctx);
    const auto *e45 = ctx.findFn("ode45");
    ASSERT_NE(e45, nullptr);
    const auto *eget = ctx.findFn("odeget");
    ASSERT_NE(eget, nullptr);

    Value tspan = Value::matrix(1, 2, ValueType::DOUBLE);
    tspan.dataMut<keel::f64>()[0] = 0.0;
    tspan.dataMut<keel::f64>()[1] = 1.0;

    Value outs[2];
    ode::ode45(Value::fromString("decay"), tspan, Value::scalar(2.0), Value(), &ctx, keel::MutArrayRef<Value>(outs, 2));
    const keel::usize m = outs[0].numel();
    ASSERT_GT(m, 2u);
    EXPECT_NEAR(outs[1].data<keel::f64>()[m - 1u], 2.0 * std::exp(-2.0), 1e-3);

    EXPECT_THROW(ode::ode23(Value::fromString("decay"), tspan, Value::scalar(2.0), Value(), static_cast<PluginContext *>(nullptr), keel::MutArrayRef<Value>(outs, 2)), Error);
}

} // namespace
