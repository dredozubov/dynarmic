// SPDX-License-Identifier: 0BSD
#include <catch2/catch_test_macros.hpp>
#include <xbyak/xbyak_util.h>

#include "A64/testenv.h"

TEST_CASE("A64 IMPDEF two-round AES pointer authentication", "[a64][pauth]") {
    using namespace Dynarmic;
    if (!Xbyak::util::Cpu{}.has(Xbyak::util::Cpu::tAESNI)) SKIP("requires AES-NI");

    constexpr u64 kernel = 0xffffffe000123458;
    constexpr u64 tagged = 0xa500000184567890;
    constexpr u64 expected[] = {
        0x9ef4ffe000123458, 0x889dffe000123458, 0xa53b000184567890, 0xa566000184567890,
    };
    A64TestEnv env;
    A64::PAuthState state{};
    for (u64 i = 0; i < 5; ++i) state.keys[i] = {0x123456789abcdef0ULL + i, 0x0fedcba987654321ULL - i};
    state.sctlr = 0xc8002000;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.pauth = &state;
    A64::Jit jit(config);

    // Each PC keeps its original encoding, exercising cached code and live key enables.
    const auto step = [&](u32 instruction) {
        const u64 pc = env.code_mem.size() * 4;
        env.code_mem.push_back(instruction);
        jit.SetPC(pc);
        env.ticks_left = 1;
        return jit.Step();
    };
    jit.SetRegister(1, 0xdead);
    for (u32 key = 0; key < 4; ++key) {
        CAPTURE(key);
        const u64 ptr = key < 2 ? kernel : tagged;
        const u32 sign = 0xdac10020 | (key << 10);
        const u32 auth = sign | 0x1000;
        jit.SetRegister(0, ptr);
        step(sign);
        REQUIRE(jit.GetRegister(0) == expected[key]);
        step(auth);
        REQUIRE(jit.GetRegister(0) == ptr);
        jit.SetRegister(0, expected[key]);
        step(key < 2 ? 0xdac143e0 : 0xdac147e0); // XPACI / XPACD
        REQUIRE(jit.GetRegister(0) == ptr);
        jit.SetRegister(0, expected[key]);
        step(sign);
        const auto corrupt = jit.GetRegister(0);
        const auto fault_pc = env.code_mem.size() * 4;
        REQUIRE(Has(step(auth), HaltReason::PointerAuthenticationFault));
        REQUIRE(jit.GetPC() == fault_pc);
        REQUIRE(jit.GetRegister(0) == corrupt);
        REQUIRE(state.esr_el1 == ((0x1cULL << 26) | (1ULL << 25) | key));
    }
    jit.SetRegister(0, kernel);
    step(0x9ac13000); // PACGA x0, x0, x1
    REQUIRE(jit.GetRegister(0) == 0x19675e2000000000);

    jit.SetRegister(2, expected[0]);
    const u64 link_pc = env.code_mem.size() * 4 + 4;
    step(0xd73f0841); // BLRAA x2, x1
    REQUIRE(jit.GetPC() == kernel);
    REQUIRE(jit.GetRegister(30) == link_pc);

    constexpr u64 base = 0x4000;
    env.MemoryWrite64(base - 8, 0x123456789abcdef0ULL);
    env.MemoryWrite64(base + 8, 0x13579bdf2468ace0ULL);
    jit.SetRegister(2, base);
    step(0xdac12be2); // PACDZA x2
    step(0xf87ffc40); // LDRAA x0, [x2, #-8]!
    REQUIRE(jit.GetRegister(0) == 0x123456789abcdef0ULL);
    REQUIRE(jit.GetRegister(2) == base - 8);

    jit.SetRegister(2, base);
    step(0xdac12fe2); // PACDZB x2
    const u64 signed_base = jit.GetRegister(2);
    step(0xf8a01440); // LDRAB x0, [x2, #8]
    REQUIRE(jit.GetRegister(0) == 0x13579bdf2468ace0ULL);
    REQUIRE(jit.GetRegister(2) == signed_base);

    // Failed authenticated control transfers and loads must fault before
    // changing LR, accessing memory, or writing back the base.
    jit.SetRegister(2, expected[0] ^ (1ULL << 50));
    jit.SetRegister(30, 0x80);
    REQUIRE(Has(step(0xd73f0841), HaltReason::PointerAuthenticationFault)); // BLRAA x2, x1
    REQUIRE(jit.GetRegister(30) == 0x80);
    jit.SetRegister(0, tagged);
    step(0xdac12be0); // PACDZA x0
    const u64 bad_base = jit.GetRegister(0) ^ (1ULL << 53);
    jit.SetRegister(2, bad_base);
    const u64 old_x0 = jit.GetRegister(0);
    REQUIRE(Has(step(0xf8201c40), HaltReason::PointerAuthenticationFault)); // LDRAA x0,[x2,#8]!
    REQUIRE(jit.GetRegister(2) == bad_base);
    REQUIRE(jit.GetRegister(0) == old_x0);

    jit.SetSP(0xdead);
    jit.SetRegister(30, kernel);
    step(0xd503237f); // PACIBSP
    REQUIRE(jit.GetRegister(30) == expected[1]);
    step(0xd65f0fff); // RETAB
    REQUIRE(jit.GetPC() == kernel);
    step(0xd5380620); // MRS x0, ID_AA64ISAR1_EL1
    REQUIRE(jit.GetRegister(0) == ((5ULL << 8) | (1ULL << 28)));
    state.sctlr = 0;
    jit.SetPC(0); // re-execute the cached PACIA with EnIA cleared
    jit.SetRegister(0, kernel);
    env.ticks_left = 1;
    jit.Step();
    REQUIRE(jit.GetRegister(0) == kernel);
}

TEST_CASE("A64 system SCTLR enable changes take effect in cached PAuth code", "[a64][system][pauth]") {
    using namespace Dynarmic;
    if (!Xbyak::util::Cpu{}.has(Xbyak::util::Cpu::tAESNI)) SKIP("requires AES-NI");
    struct Env final : A64TestEnv {
        unsigned sign_fetches = 0;
        std::optional<u32> MemoryReadCode(u64 pc) override {
            if (pc == 0) ++sign_fetches;
            return A64TestEnv::MemoryReadCode(pc);
        }
    } env;
    env.code_mem = {0xdac10020, 0xd5181002}; // PACIA x0,x1; MSR SCTLR_EL1,x2
    A64::SystemRegisters sys;
    A64::PAuthState pac;
    pac.keys[0] = {0x123456789abcdef0ULL, 0x0fedcba987654321ULL};
    sys.sctlr_el1 = pac.sctlr = 1 | (1ULL << 31);
    A64::UserConfig config{};
    config.system = &sys;
    config.pauth = &pac;
    config.callbacks = &env;
    config.check_halt_on_memory_access = true;
    config.system_split_ttbr = true;
    A64::Jit jit(config);
    const auto step = [&](u64 pc) {
        jit.SetPC(pc);
        env.ticks_left = 1;
        jit.Step();
    };
    constexpr u64 ptr = 0xffffffe000123458;
    constexpr u64 signed_ptr = 0x9ef4ffe000123458;
    jit.SetRegister(0, ptr);
    jit.SetRegister(1, 0xdead);
    step(0);
    REQUIRE(jit.GetRegister(0) == signed_ptr);
    const u64 generation = sys.translation_generation;
    for (bool enable : {false, true}) {
        jit.SetRegister(2, 1 | (u64{enable} << 31));
        step(4);
        jit.SetRegister(0, ptr);
        step(0);
        REQUIRE(jit.GetRegister(0) == (enable ? signed_ptr : ptr));
        REQUIRE(env.sign_fetches == 1);
        REQUIRE(sys.translation_generation == generation);
    }
}
