// SPDX-License-Identifier: 0BSD
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <cstring>
#include <map>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include "A64/testenv.h"
#include "dynarmic/backend/x64/native_replay_set.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace {
class SystemTestEnv : public A64TestEnv {
public:
    Dynarmic::A64::SystemRegisters sys;
    Dynarmic::A64::Jit* cpu = nullptr;
    static constexpr u64 user_page = 0x8000;

    u64 MemoryRead64(u64 address) override {
        if (address == user_page && (cpu->GetPstate() & 0x400004) == 0x400004) {
            // Same-EL, 32-bit instruction, level 3 permission fault on a read.
            sys.data_abort = {address, 0x9600000f};
            cpu->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
            return 0;
        }
        return A64TestEnv::MemoryRead64(address);
    }
};
}

TEST_CASE("A64 private system dispatch retires blocks without a shared lookup map", "[a64][system][dispatch]") {
    using namespace Dynarmic;
    const auto mapped_bytes = [] {
        std::ifstream maps("/proc/self/maps");
        size_t bytes = 0;
        for (std::string line; std::getline(maps, line);) {
            unsigned long first = 0, last = 0;
            if (line.find("[anon:a64:lfmap]") != std::string::npos &&
                std::sscanf(line.c_str(), "%lx-%lx", &first, &last) == 2)
                bytes += last - first;
        }
        return bytes;
    };
    SystemTestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    const auto baseline = mapped_bytes();
    {
        config.shared_translations = true;
        auto shared = A64::Jit::MakeSharedCode(config);
        if (mapped_bytes() == baseline) SKIP("requires named JIT mappings in Linux procfs");
        REQUIRE(mapped_bytes() > baseline);
    }
    config.shared_translations = false;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    env.code_mem = {0x91000400, 0xd4000002}; // ADD x0,x0,#1; HVC
    for (u32 increment : {1u, 2u, 1u}) {
        env.code_mem[0] = 0x91000000 | (increment << 10);
        jit.InvalidateSystemTranslations();
        jit.SetPC(0);
        jit.SetRegister(0, 7);
        env.ticks_left = 10;
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
        REQUIRE(jit.GetRegister(0) == 7 + increment);
        REQUIRE(mapped_bytes() == baseline);
    }
}

TEST_CASE("A64 system optimized register writes retain a load fault to XZR", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    // MOV X0,#1; ADD X0,X0,#2; LDR XZR,[X1]; MOV X0,#7; ADD X0,X0,#2; HVC
    env.code_mem = {0xd2800020, 0x91000800, 0xf940003f, 0xd28000e0, 0x91000800, 0xd4000002};
    env.sys.vbar_el1 = 0x4000;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    SECTION("unoptimized reference") { config.optimizations = no_optimizations; }
    SECTION("default system optimizer") {}
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetRegister(1, env.user_page);
    for (bool denied : {false, true, false}) {
        jit.SetPstate(denied ? 0x400005 : 5);
        jit.SetPC(0);
        jit.SetRegister(0, 0);
        env.ticks_left = 100;
        const auto reason = jit.Run();
        if (denied) {
            REQUIRE(jit.GetPC() == env.sys.vbar_el1 + 0x200);
            REQUIRE(env.sys.far_el1 == env.user_page);
            REQUIRE(env.sys.esr_el1 == 0x9600000f);
            REQUIRE(env.sys.elr_el1 == 8);
            REQUIRE(jit.GetRegister(0) == 3);
        } else {
            REQUIRE(Has(reason, HaltReason::Hypercall));
            REQUIRE(jit.GetRegister(0) == 9);
        }
    }
}

TEST_CASE("A64 system cached indirect branches and returns respect the cycle budget", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    REQUIRE(config.HasOptimization(OptimizationFlag::FastDispatch));
    REQUIRE(config.HasOptimization(OptimizationFlag::ReturnStackBuffer));
    A64::Jit jit(config);
    env.cpu = &jit;
    constexpr u32 hvc = 0xd4000002;
    u64 resume_pc = 0, remaining = 0;
    SECTION("BR hits the fast dispatch table") {
        // SUBS x0,x0,#1; CSEL x3,x1,x2,NE; BR x3; HVC #0
        env.code_mem = {0xf1000400, 0x9a821023, 0xd61f0060, hvc};
        jit.SetRegister(1, 0);
        jit.SetRegister(2, 12);
        remaining = 7;
    }
    SECTION("BLR and RET hit a warmed continuation") {
        // BLR x4; HVC #0; (callee) ADD x0,x0,#1; RET
        env.code_mem = {0xd63f0080, hvc, 0x91000400, 0xd65f03c0};
        jit.SetRegister(4, 8);
        resume_pc = 4;
        remaining = 9;
    }
    // Run to the sentinel twice so a translated call site can push a linked
    // return address. The sentinel also bounds the test on an unguarded JIT.
    for (unsigned warm = 0; warm < 2; ++warm) {
        jit.SetRegister(0, 8);
        jit.SetPC(0);
        env.ticks_left = 100;
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
    }
    jit.SetPC(0);
    jit.SetRegister(0, 8);
    env.ticks_left = 3;
    REQUIRE(static_cast<u32>(jit.Run()) == 0);
    REQUIRE(env.ticks_left == 0);
    REQUIRE(jit.GetPC() == resume_pc);
    REQUIRE(jit.GetRegister(0) == remaining);
    env.ticks_left = 100;
    REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
}

TEST_CASE("A64 system checkpoint yields at precise warmed block entries", "[a64][system][tlbi]") {
    using namespace Dynarmic;
    struct WakeEnv final : SystemTestEnv {
        std::atomic<u32> request{0};
        bool publish = false;
        bool fault = false;
        unsigned completed_stores = 0;
        void MemoryWrite64(u64 va, u64 value) override {
            if (publish) request.store(1, std::memory_order_release);
            if (fault) {
                sys.data_abort = {va, 0x9600004f}; // EL1 write permission fault
                cpu->HaltExecution(HaltReason::MemoryAbort);
                return;
            }
            ++completed_stores;
            A64TestEnv::MemoryWrite64(va, value);
        }
    } env;
    constexpr u32 store = 0xf9000140; // STR x0,[x10]
    constexpr u32 add1 = 0x91000421;  // ADD x1,x1,#1
    constexpr u32 add2 = 0x91000442;  // ADD x2,x2,#1
    constexpr u32 hvc = 0xd4000002;   // HVC #0
    constexpr u64 address = 0x8000;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    bool enabled = true, same_block_hvc = false, fault = false;
    unsigned retired = 3;
    u64 successor = 16;
    env.code_mem = {store, add1, 0x14000002, 0, add2, hvc}; // direct B from 8 to 16
    SECTION("warmed direct link") {}
    SECTION("warmed BR fast dispatch") { env.code_mem[2] = 0xd61f0160; } // BR x11
    SECTION("warmed BLR fast dispatch") { env.code_mem[2] = 0xd63f0160; }
    SECTION("warmed RET prediction") {
        env.code_mem = {0x94000003, add2, hvc, store, add1, 0xd65f03c0}; // BL 12, callee RET to 4
        retired = 4;
        successor = 4;
    }
    SECTION("linked page fallthrough") {
        env.code_mem_start_address = 0xff8;
        env.code_mem = {store, add1, add2, hvc};
        retired = 2;
        successor = 0x1000;
    }
    SECTION("existing default config completes normally") { enabled = false; }
    SECTION("simultaneous HVC remains visible") {
        same_block_hvc = true;
        env.code_mem[2] = hvc;
    }
    SECTION("simultaneous data abort retains its fault PC") { fault = true; }
    if (enabled) config.system_checkpoint_request = &env.request;
    env.sys.vbar_el1 = 0x4000;
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetRegister(0, 0x1234);
    jit.SetRegister(10, address);
    jit.SetRegister(11, successor);
    const auto start = [&] {
        jit.SetPC(env.code_mem_start_address);
        jit.SetRegister(1, 0);
        jit.SetRegister(2, 0);
        env.ticks_left = 100;
    };
    // Warm both endpoints and the caller's return prediction before publishing.
    for (int i = 0; i < 2; ++i) {
        start();
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
    }
    start();
    jit.SetRegister(0, 0x5678);
    env.completed_stores = 0;
    env.fault = fault;
    env.publish = true;
    const auto reason = jit.Run();
    if (fault) {
        REQUIRE(env.completed_stores == 0);
        REQUIRE(env.sys.elr_el1 == env.code_mem_start_address);
        REQUIRE(env.sys.far_el1 == address);
        REQUIRE(env.sys.esr_el1 == 0x9600004f);
        REQUIRE(jit.GetPC() == env.sys.vbar_el1 + 0x200);
        REQUIRE(jit.GetRegister(1) == 0);
        return;
    }
    REQUIRE(env.completed_stores == 1);
    REQUIRE(env.A64TestEnv::MemoryRead64(address) == 0x5678);
    REQUIRE(jit.GetRegister(1) == 1);
    if (!enabled || same_block_hvc) {
        REQUIRE(Has(reason, HaltReason::Hypercall));
        REQUIRE(jit.GetPC() == (same_block_hvc ? 12 : successor + 8));
        return;
    }
    REQUIRE(static_cast<u32>(reason) == 0);
    REQUIRE(jit.GetPC() == successor);
    REQUIRE(jit.GetRegister(2) == 0);
    REQUIRE(env.ticks_left == 100 - retired);
    // Holding the request yields again at exactly the same instruction.
    REQUIRE(static_cast<u32>(jit.Run()) == 0);
    REQUIRE(env.ticks_left == 100 - retired);
    REQUIRE(jit.GetPC() == successor);
    REQUIRE(Has(jit.Step(), HaltReason::Step));
    REQUIRE(jit.GetPC() == successor + 4);
    REQUIRE(jit.GetRegister(2) == 1);
    env.request.store(0, std::memory_order_release);
    REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
    REQUIRE(env.completed_stores == 1);
}

TEST_CASE("A64 EL1 synchronous vectors and banked stack pointers", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    env.code_mem.resize(0x1000 / 4, 0x14000000); // A branch to itself ends each unused block.
    const auto program = [&](size_t pc, std::initializer_list<u32> words) {
        std::copy(words.begin(), words.end(), env.code_mem.begin() + pc / 4);
    };
    constexpr u64 vectors = 0x800;
    program(0, {0xd518c000, 0xd5184101, 0xd5184022, 0xd5184003, 0xd69f03e0});
    program(0x100, {0xd4001001, 0xd53bd06c, 0xd51bd06c}); // SVC, read user TLS, prohibited write
    program(vectors + 0x400, {0xd5385204, 0xd5384245, 0xd5384106, 0xd5384027, 0xd5384008,
                              0xd50040bf, 0xd50041bf, 0xd50342ff, 0xd50341df, 0xf940016a,
                              0xd69f03e0});
    program(vectors + 0x200, {0xd500409f, 0xd5384269});
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    env.sys.sp_el1 = 0x9000;
    env.sys.tpidrro_el0 = 0x12345678;
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetRegister(0, vectors + 1); // VBAR ignores the low 11 bits.
    jit.SetRegister(1, 0x7000);
    jit.SetRegister(2, 0x100);
    jit.SetRegister(3, 0xa0000000);
    jit.SetRegister(10, 0x55);
    jit.SetRegister(11, env.user_page);
    const auto step = [&] {
        env.ticks_left = 1;
        jit.Step();
    };
    for (int i = 0; i < 5; ++i) step();
    REQUIRE(jit.GetPstate() == 0xa0000000);
    REQUIRE(jit.GetSP() == 0x7000);
    REQUIRE(jit.GetPC() == 0x100);
    step();
    REQUIRE(jit.GetPC() == vectors + 0x400);
    REQUIRE(jit.GetSP() == 0x9000);
    REQUIRE(jit.GetPstate() == 0xa04003c5);
    for (int i = 0; i < 5; ++i) step();
    REQUIRE(jit.GetRegister(4) == 0x56000080);
    REQUIRE(jit.GetRegister(5) == 4);
    REQUIRE(jit.GetRegister(6) == 0x7000);
    REQUIRE(jit.GetRegister(7) == 0x104);
    REQUIRE(jit.GetRegister(8) == 0xa0000000);
    step(); // SPSel=0
    REQUIRE(jit.GetSP() == 0x7000);
    step(); // SPSel=1
    REQUIRE(jit.GetSP() == 0x9000);
    step(); // DAIFClr #2
    REQUIRE((jit.GetPstate() & 0x3c0) == 0x340);
    step(); // DAIFSet #1
    step(); // LDR from a user-accessible page with PAN set
    REQUIRE(jit.GetPC() == vectors + 0x200);
    REQUIRE(env.sys.far_el1 == env.user_page);
    REQUIRE(env.sys.elr_el1 == vectors + 0x400 + 9 * 4);
    REQUIRE(env.sys.esr_el1 == 0x9600000f);
    REQUIRE(jit.GetRegister(10) == 0x55);
    step(); // PAN=0
    step(); // MRS PAN
    REQUIRE(jit.GetRegister(9) == 0);
    // The nested handler restores the user return state saved by the outer handler.
    jit.SetRegister(2, jit.GetRegister(7));
    jit.SetRegister(3, jit.GetRegister(8));
    jit.SetPC(8);
    for (int i = 0; i < 3; ++i) step();
    REQUIRE(jit.GetPC() == 0x104);
    step();
    REQUIRE(jit.GetRegister(12) == env.sys.tpidrro_el0);
    step();
    REQUIRE(jit.GetPC() == vectors + 0x400);
    REQUIRE(env.sys.elr_el1 == 0x108);
    REQUIRE(env.sys.esr_el1 == 0x02000000);
}

TEST_CASE("A64 local exclusive reservations clear on CLREX and exception return", "[a64][system][exclusive]") {
    using namespace Dynarmic;
    alignas(16) char backing[0x2000]{};
    A64FastmemTestEnv env(backing);
    ExclusiveMonitor monitor{1};
    A64::SystemRegisters sys{};
    A64::UserConfig config{};
    config.callbacks = &env;
    config.global_monitor = &monitor;
    config.system = &sys;
    config.check_halt_on_memory_access = true;
    SECTION("Callback memory") {}
    SECTION("Inline fastmem") {
        config.fastmem_pointer = reinterpret_cast<uintptr_t>(backing);
        config.fastmem_exclusive_access = true;
    }
    constexpr u64 address = 0x1000;
    sys.vbar_el1 = 0x800;
    env.write<u32>(0x00, 0xc85f7c20); // LDXR x0,[x1]
    env.write<u32>(0x04, 0xc8027c23); // STXR w2,x3,[x1]
    env.write<u32>(0x08, 0xc85f7c24); // LDXR x4,[x1]
    env.write<u32>(0x0c, 0xd5033f5f); // CLREX
    env.write<u32>(0x10, 0xc8057c26); // STXR w5,x6,[x1]
    env.write<u32>(0x14, 0xc85f7c27); // LDXR x7,[x1]
    env.write<u32>(0x18, 0xd4000841); // SVC #0x42
    env.write<u32>(0x1c, 0xc8087c26); // STXR w8,x6,[x1]
    env.write<u32>(0x20, 0xd4000aa2); // HVC #0x55
    env.write<u32>(sys.vbar_el1 + 0x200, 0xd69f03e0); // ERET from EL1h
    env.write<u64>(address, 11);

    A64::Jit jit(config);
    jit.SetRegister(1, address);
    jit.SetRegister(2, 99);
    jit.SetRegister(3, 22);
    jit.SetRegister(6, 33);
    env.ticks_left = 32;
    REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
    REQUIRE(jit.GetPC() == 0x24);
    REQUIRE(sys.esr_el1 == 0x56000042);
    REQUIRE(sys.elr_el1 == 0x1c);
    REQUIRE(jit.GetRegister(0) == 11);
    REQUIRE(jit.GetRegister(2) == 0);
    REQUIRE(jit.GetRegister(4) == 22);
    CHECK(jit.GetRegister(5) == 1);
    CHECK(jit.GetRegister(7) == 22);
    CHECK(jit.GetRegister(8) == 1);
    CHECK(env.read<u64>(address) == 22);
}

TEST_CASE("A64 kernel counter control and EL0 counter traps", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    env.code_mem = {
        0xd538e109, 0xaa081128, 0xb2400d08, 0xd518e108, // XNU wfe_timeout_init
        0xd53be043, 0xd53be026, 0xd53be004,             // CNTVCT x3, CNTPCT x6, CNTFRQ x4
        0xd53be0c1, 0xd53be0a5, 0x14000000,             // CNTVCTSS x1, CNTPCTSS x5, B .
    };
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    env.sys.vbar_el1 = 0x800;
    const auto step_at = [&](u64 pc) {
        jit.SetPC(pc);
        env.ticks_left = 1;
        jit.Step();
    };
    jit.SetPstate(5);
    jit.SetRegister(8, 7);
    for (u64 pc = 0; pc < 16; pc += 4) step_at(pc);
    step_at(0);
    REQUIRE(jit.GetRegister(9) == 0x7f);
    jit.SetRegister(8, 2); // Permit virtual count only.
    step_at(12);
    jit.SetPstate(0);
    step_at(16);
    REQUIRE(jit.GetRegister(3) != 0);
    step_at(24);
    REQUIRE(jit.GetRegister(4) == config.cntfrq_el0);
    step_at(28);
    REQUIRE(jit.GetRegister(1) != 0);
    step_at(20);
    REQUIRE(jit.GetPC() == 0xc00);
    REQUIRE(env.sys.elr_el1 == 20);
    REQUIRE(env.sys.esr_el1 == 0x6232f8c1);
    jit.SetRegister(8, ~u64{2}); // Permit physical count only; reserved bits read zero.
    step_at(12);
    step_at(0);
    REQUIRE(jit.GetRegister(9) == 0x203fdu);
    jit.SetPstate(0);
    step_at(32);
    REQUIRE(jit.GetRegister(5) != 0);
    step_at(16);
    REQUIRE(env.sys.esr_el1 == 0x6234f861);
    jit.SetPstate(0);
    step_at(12); // EL0 cannot change the controls.
    REQUIRE(env.sys.esr_el1 == 0x02000000);
    REQUIRE(env.sys.cntkctl_el1 == 0x203fdu);
}

TEST_CASE("A64 context ID and generic timer compare registers", "[a64][system]") {
    using namespace Dynarmic;
    struct TimerEnv : SystemTestEnv {
        u64 now = 1000;
        u64 GetCNTPCT() override { return now; }
    } env;
    env.code_mem = {
        0xd518d020, 0xd538d021, // MSR / MRS CONTEXTIDR_EL1
        0xd51be302, 0xd53be343, // write virtual TVAL, read virtual CVAL
        0xd51be324, 0xd53be325, // write / read virtual CTL
        0xd53be226, 0xd538c107, // read physical CTL and ISR_EL1
        0xd51be248, 0xd53be209, // write physical CVAL, read physical TVAL
        0x14000000,
    };
    A64::UserConfig config{};
    config.system = &env.sys;
    config.callbacks = &env;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    const auto step = [&](u64 pc) {
        jit.SetPC(pc);
        env.ticks_left = 1;
        jit.Step();
    };
    jit.SetPstate(5);
    jit.SetRegister(0, 0x123456789ULL);
    step(0);
    step(4);
    REQUIRE(jit.GetRegister(1) == 0x23456789);
    jit.SetRegister(2, 10);
    step(8);
    step(12);
    REQUIRE(jit.GetRegister(3) == 1010);
    jit.SetRegister(4, 3);
    step(16);
    step(20);
    REQUIRE(jit.GetRegister(5) == 3);
    env.now = 1010;
    step(20);
    REQUIRE(jit.GetRegister(5) == 7); // Even when the timer's interrupt is masked.
    step(24);
    REQUIRE(jit.GetRegister(6) == 0);
    env.sys.interrupt_status = 0x80;
    step(28);
    REQUIRE(jit.GetRegister(7) == 0x80);
    jit.SetRegister(8, 1007);
    step(32);
    step(36);
    REQUIRE(jit.GetRegister(9) == 0xfffffffd);
    env.sys.cntkctl_el1 = 1u << 8; // EL0 can program only the virtual timer.
    jit.SetPstate(0);
    jit.SetRegister(2, 0xffffffff);
    step(8);
    step(12);
    REQUIRE(jit.GetRegister(3) == 1009);
    step(32);
    REQUIRE(env.sys.esr_el1 == 0x6234f904); // Trapped MSR CNTP_CVAL_EL0, x8.
    REQUIRE(env.sys.physical_timer.compare == 1007);
}

TEST_CASE("A64 cache discovery and stage-one address probes", "[a64][system]") {
    using namespace Dynarmic;
    struct Env : SystemTestEnv {
        u64 address = 0;
        bool user = false, write = false;
        std::optional<u64> AddressTranslate(u64 va, bool from_user, bool writing) override {
            address = va;
            user = from_user;
            write = writing;
            return writing ? 0x81f : 0x12345b80;
        }
    } env;
    env.code_mem = {0xd5380000, 0xd5390021, 0xd51a0002, 0xd5390003, 0xd5380504,
                    0xd5087805, 0xd5087865, 0xd5387406, 0x14000000};
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    const auto step = [&](u64 pc) {
        env.ticks_left = 1;
        jit.SetPC(pc);
        jit.Step();
    };
    step(0); // MRS MIDR_EL1
    step(4); // MRS CLIDR_EL1
    REQUIRE(jit.GetRegister(0) == config.midr_el1);
    REQUIRE((jit.GetRegister(1) & 0x3f) == 0x23);
    for (u64 selector : {0, 1, 2, 15}) {
        jit.SetRegister(2, selector);
        step(8);  // MSR CSSELR_EL1
        step(12); // MRS CCSIDR_EL1
        REQUIRE(jit.GetRegister(3) == config.ccsidr_el1[selector]);
    }
    jit.SetRegister(4, ~u64{0});
    step(16); // MRS ID_AA64DFR0_EL1
    REQUIRE(jit.GetRegister(4) == 0);
    jit.SetRegister(5, 0x87654321);
    env.sys.far_el1 = 0x8000;
    env.sys.esr_el1 = 123;
    step(20); // AT S1E1R
    step(28); // MRS PAR_EL1
    REQUIRE(env.address == 0x87654321);
    REQUIRE_FALSE(env.user);
    REQUIRE_FALSE(env.write);
    REQUIRE(jit.GetRegister(6) == 0x12345b80);
    step(24); // AT S1E0W
    step(28);
    REQUIRE(env.user);
    REQUIRE(env.write);
    REQUIRE(jit.GetRegister(6) == 0x81f);
    REQUIRE(env.sys.far_el1 == 0x8000);
    REQUIRE(env.sys.esr_el1 == 123);
    jit.SetPstate(0);
    step(20); // AT from EL0 takes the synchronous exception.
    REQUIRE(jit.GetPC() == 0x400);
    REQUIRE(env.sys.elr_el1 == 20);
    REQUIRE(env.sys.par_el1 == 0x81f);
}

TEST_CASE("A64 EL1 feature discovery for the user commpage", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    // The feature-register reads in the guest's commpage_populate, all targeting x0.
    struct Probe {
        u32 opcode;
        u64 value;
    };
    constexpr Probe probes[] = {
        {0xd5380400, 0x11},       // PFR0: EL0/EL1, FP and AdvSIMD
        {0xd5380420, 0},          // PFR1
        {0xd5380440, 0},          // PFR2
        {0xd5380480, 0},          // ZFR0
        {0xd5380600, 0x11120},    // ISAR0: cryptography and CRC
        {0xd5380620, 0},          // ISAR1 with PAuth disabled
        {0xd5380640, 0},          // ISAR2
        {0xd5380700, 0x0f000025}, // MMFR0: 4 KiB, 16-bit ASIDs, 48-bit PA
        {0xd5380720, 1u << 20},   // MMFR1: PAN
        {0xd5380740, 0},          // MMFR2
    };
    for (const auto& probe : probes) env.code_mem.push_back(probe.opcode);
    env.code_mem.push_back(0xd5180400); // MSR to read-only PFR0
    env.code_mem.push_back(0x14000000);
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    env.sys.vbar_el1 = 0x800;
    A64::Jit jit(config);
    jit.SetPstate(5);
    const auto step = [&] {
        env.ticks_left = 1;
        jit.Step();
    };
    u64 pc = 0;
    for (const auto& probe : probes) {
        jit.SetRegister(0, ~u64{0});
        step();
        pc += 4;
        REQUIRE(jit.GetPC() == pc);
        REQUIRE(jit.GetRegister(0) == probe.value);
    }
    step();
    REQUIRE(jit.GetPC() == 0xa00);
    REQUIRE(env.sys.elr_el1 == pc);
    REQUIRE(env.sys.esr_el1 == 0x02000000);
    jit.SetPC(0);
    jit.SetPstate(0);
    step();
    REQUIRE(jit.GetPC() == 0xc00);
    REQUIRE(env.sys.elr_el1 == 0);
    REQUIRE(env.sys.esr_el1 == 0x02000000);
}

TEST_CASE("A64 system cache maintenance and translated instructions", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    env.code_mem = {0xd50b7424, 0xd508831f, 0xd50b7523, 0xd2800020, 0x14000000};
    // DC ZVA,x4; TLBI VMALLE1IS; IC IVAU,x3; MOV x0,#1; B .
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    config.dczid_el0 = 4; // 64-byte lines
    A64::Jit jit(config);
    env.cpu = &jit;
    const auto step_at = [&](u64 pc) {
        env.ticks_left = 1;
        jit.SetPC(pc);
        return jit.Step();
    };
    constexpr u64 line = 0x8100;
    for (u64 i = line - 1; i <= line + 64; ++i) env.MemoryWrite8(i, 0xcc);
    jit.SetRegister(4, line + 61);
    step_at(0);
    REQUIRE(env.MemoryRead8(line - 1) == 0xcc);
    for (u64 i = line; i < line + 64; ++i) REQUIRE(env.MemoryRead8(i) == 0);
    REQUIRE(env.MemoryRead8(line + 64) == 0xcc);
    const auto old_generation = env.sys.translation_generation;
    REQUIRE(Has(step_at(4), HaltReason::CacheInvalidation));
    REQUIRE(env.sys.translation_generation != old_generation);

    step_at(12);
    REQUIRE(jit.GetRegister(0) == 1);
    env.code_mem[3] = 0xd2800040; // MOV x0,#2
    jit.SetRegister(3, 12);
    REQUIRE(Has(step_at(8), HaltReason::CacheInvalidation));
    step_at(12);
    REQUIRE(jit.GetRegister(0) == 2);
}

namespace {
class TlbTestEnv : public SystemTestEnv {
public:
    Dynarmic::A64::SystemTlb tlb;
    std::array<u8, 4096> data{};
    u8* data_page = data.data();
    unsigned reads = 0, writes = 0, fetches = 0;

    std::optional<u32> MemoryReadCode(u64 va) override {
        ++fetches;
        if (va < 4096)
            tlb.Fill(va, Dynarmic::A64::MemoryPermission::Execute, reinterpret_cast<u8*>(code_mem.data()));
        return A64TestEnv::MemoryReadCode(va);
    }

    u64 MemoryRead64(u64 va) override {
        ++reads;
        if ((va & 4095) > 4088) return 0xaabb; // Split access must take the callback.
        if (va == user_page && (cpu->GetPstate() & 0x400004) == 0x400004)
            return SystemTestEnv::MemoryRead64(va);
        tlb.Fill(va, Dynarmic::A64::MemoryPermission::Read, data_page);
        u64 value;
        std::memcpy(&value, data_page + (va & 4095), sizeof(value));
        return value;
    }

    void MemoryWrite64(u64 va, u64 value) override {
        ++writes;
        tlb.Fill(va, Dynarmic::A64::MemoryPermission::Write, data_page);
        std::memcpy(data_page + (va & 4095), &value, sizeof(value));
    }
};
}

TEST_CASE("A64 x64 TLB hits use the current EL, access kind, PAN and generation", "[a64][system]") {
    using namespace Dynarmic;
    TlbTestEnv env;
    env.code_mem.resize(1024, 0x14000000);
    env.code_mem[0] = 0xf9400020; // LDR x0,[x1]
    env.code_mem[1] = 0xf9000022; // STR x2,[x1]
    env.code_mem[2] = 0xd508831f; // TLBI VMALLE1IS
    env.code_mem[3] = 0xd500419f; // MSR PAN,#1
    env.sys.tlb = &env.tlb;
    env.sys.sctlr_el1 = 1;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    const auto step = [&](u64 pc) {
        jit.SetPC(pc);
        env.ticks_left = 1;
        jit.Step();
    };
    jit.SetRegister(1, env.user_page);
    jit.SetRegister(2, 0xfeed);
    step(0);
    step(4);
    jit.SetRegister(2, 0xabcd);
    step(4);
    step(0);
    REQUIRE(jit.GetRegister(0) == 0xabcd);
    REQUIRE(env.reads == 1);
    REQUIRE(env.writes == 1);
    REQUIRE(env.fetches == 1);
    jit.SetRegister(1, env.user_page + 4095);
    step(0);
    REQUIRE(jit.GetRegister(0) == 0xaabb);
    REQUIRE(env.reads == 2);
    jit.SetRegister(1, env.user_page);
    step(8);
    step(0);
    REQUIRE(env.reads == 3);
    REQUIRE(env.fetches == 2);
    step(12);
    step(0);
    REQUIRE(env.reads == 4);
    REQUIRE(env.sys.far_el1 == env.user_page);
    REQUIRE(env.sys.esr_el1 == 0x9600000f);
    jit.SetPstate(0);
    step(0);
    step(4);
    REQUIRE(env.reads == 5);
    REQUIRE(env.writes == 2);
    REQUIRE(env.fetches == 3);
}

TEST_CASE("A64 TLBI reports local or inner-shareable scope before the next instruction", "[a64][system][tlbi]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    SECTION("default single-CPU configuration") {}
    SECTION("report TLBI scope") { config.hook_tlbi = true; }
    A64::Jit jit(config);
    env.cpu = &jit;
    for (u32 crm : {3u, 7u}) {
        for (u32 op2 : {0u, 1u, 2u, 3u, 5u, 7u}) {
            const auto pc = env.code_mem.size() * 4;
            const u32 rt = op2 == 0 ? 31 : 1;
            env.code_mem.push_back(0xd5088000 | (crm << 8) | (op2 << 5) | rt);
            env.code_mem.push_back(0x91000442); // ADD x2,x2,#1
            env.code_mem.push_back(0xd4000022); // HVC #1
            jit.SetPC(pc);
            jit.SetRegister(2, 0);
            env.ticks_left = 10;
            const auto before = env.sys.translation_generation;
            const auto hr = jit.Run();
            CAPTURE(crm, op2);
            REQUIRE(Has(hr, HaltReason::CacheInvalidation));
            REQUIRE(Has(hr, HaltReason::InnerShareableTLBI) == (config.hook_tlbi && crm == 3));
            REQUIRE(Has(hr, HaltReason::LocalTLBI) == (config.hook_tlbi && crm == 7));
            REQUIRE(env.sys.translation_generation == before + 1);
            REQUIRE(jit.GetPC() == pc + 4);
            REQUIRE(jit.GetRegister(2) == 0);
            env.ticks_left = 10;
            REQUIRE(jit.Run() == HaltReason::Hypercall);
            REQUIRE(jit.GetRegister(2) == 1);
        }
    }
    const auto before = env.sys.translation_generation;
    const auto invalid_pc = env.code_mem.size() * 4;
    env.code_mem.push_back(0xd508839f); // Reserved op2=4 in the inner-shareable group.
    jit.SetPC(invalid_pc);
    env.ticks_left = 1;
    REQUIRE(jit.Step() == HaltReason::Step);
    REQUIRE(env.sys.elr_el1 == invalid_pc);
    REQUIRE(env.sys.esr_el1 == 0x02000000);
    REQUIRE(env.sys.translation_generation == before);
    jit.SetPstate(0);
    jit.SetPC(0); // A valid VMALLE1IS encoding at EL0 is undefined.
    env.ticks_left = 1;
    const auto denied = jit.Step();
    REQUIRE(Has(denied, HaltReason::Step));
    REQUIRE_FALSE(Has(denied, HaltReason::LocalTLBI | HaltReason::InnerShareableTLBI));
    REQUIRE(env.sys.esr_el1 == 0x02000000);
    REQUIRE(env.sys.translation_generation == before);
}

TEST_CASE("A64 observes original inner-shareable TLBI operands without changing their scope", "[a64][system][tlbi]") {
    using namespace Dynarmic;
    using Kind = A64::SystemTlbiClass;
    struct Env : SystemTestEnv {
        unsigned count = 0;
        u64 pc = 0, operand = 0;
        u32 instruction = 0;
        Kind kind = Kind::Other;
    } env;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.system_split_ttbr = true;
    config.check_halt_on_memory_access = true;
    config.hook_tlbi = true;
    config.observe_tlbi_is = [](A64::UserCallbacks* cb, u64 pc, u32 word, u64 operand, Kind kind) {
        auto& e = *static_cast<Env*>(cb);
        ++e.count;
        e.pc = pc;
        e.instruction = word;
        e.operand = operand;
        e.kind = kind;
    };
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetPstate(5);
    constexpr u64 tcr = (u64{2} << 30) | (u64{25} << 16) | 16;
    constexpr u64 upper = 0x42ULL << 48 | 0x0fff'ffff'f123ULL;
    constexpr u32 vale = 0xd50883a4; // VALE1IS x4
    struct Event { u32 word; u64 operand, tcr, sctlr; Kind kind; };
    for (const Event& event : {
             Event{0xd508831f, 0, tcr, 1, Kind::VmAll},
             Event{0xd5088344, u64{42} << 48, tcr, 1, Kind::Asid},
             Event{vale, u64{42} << 48 | 0x1234, tcr, 1, Kind::LowerVa},
             Event{vale, upper, tcr, 1, Kind::UpperVa},
             Event{0xd50883e4, upper, tcr, 1, Kind::ReservedOperand}, // VAALE1IS x4
             Event{vale, upper | (u64{1} << 44), tcr, 1, Kind::TtlHint},
             Event{vale, upper, tcr, 0, Kind::UnsupportedRegime},
             Event{vale, upper, tcr & ~(u64{3} << 30), 1, Kind::UnsupportedGranule},
             Event{vale, upper, tcr | (u64{63} << 16), 1, Kind::UnsupportedWidth},
             Event{vale, upper ^ (u64{1} << 42), tcr, 1, Kind::NonCanonicalVa}}) {
        const auto pc = env.code_mem.size() * 4;
        env.code_mem.push_back(event.word);
        jit.SetPC(pc);
        jit.SetRegister(4, event.operand);
        env.sys.tcr_el1 = event.tcr;
        env.sys.sctlr_el1 = event.sctlr;
        env.ticks_left = 10;
        const auto count = env.count;
        REQUIRE(Has(jit.Run(), HaltReason::InnerShareableTLBI));
        REQUIRE(env.count == count + 1);
        REQUIRE(env.pc == pc);
        REQUIRE(env.instruction == event.word);
        REQUIRE(env.operand == event.operand);
        REQUIRE(env.kind == event.kind);
        REQUIRE(env.sys.tlbi_lower_va == (event.kind == Kind::LowerVa));
    }
    const auto count = env.count;
    env.code_mem.push_back(0xd50887a4); // local VALE1 x4
    jit.SetPC((env.code_mem.size() - 1) * 4);
    env.ticks_left = 10;
    REQUIRE(Has(jit.Run(), HaltReason::LocalTLBI));
    jit.SetPC(0);
    jit.SetPstate(0); // TLBI at EL0 traps before publication.
    env.ticks_left = 1;
    jit.Step();
    REQUIRE(env.count == count);
}

TEST_CASE("A64 reports broadcast IC IALLUIS after local invalidation", "[a64][system][icache]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    config.hook_tlbi = true;
    SECTION("TLBI reporting alone") {}
    SECTION("also report broadcast IC") { config.hook_ic_ialluis = true; }
    A64::Jit jit(config);
    env.cpu = &jit;
    for (u32 op : {0xd508711fu, 0xd508751fu, 0xd50b7520u}) { // IALLUIS, IALLU, IVAU x0
        const auto pc = env.code_mem.size() * 4;
        env.code_mem.insert(env.code_mem.end(), {op, 0x91000442, 0xd4000022}); // ADD x2,x2,#1; HVC #1
        jit.SetPstate(5);
        jit.SetPC(pc);
        jit.SetRegister(2, 0);
        env.ticks_left = 10;
        const auto hr = jit.Run();
        CAPTURE(op, config.hook_ic_ialluis);
        REQUIRE(Has(hr, HaltReason::CacheInvalidation));
        REQUIRE_FALSE(Has(hr, HaltReason::LocalTLBI | HaltReason::InnerShareableTLBI));
        REQUIRE(Has(hr, HaltReason::InnerShareableIC) == (op == 0xd508711f && config.hook_ic_ialluis));
        REQUIRE(jit.GetPC() == pc + 4);
        REQUIRE(jit.GetRegister(2) == 0);
    }
    jit.SetPstate(0);
    jit.SetPC(0);
    env.ticks_left = 1;
    REQUIRE_FALSE(Has(jit.Step(), HaltReason::InnerShareableIC));
    REQUIRE(env.sys.esr_el1 == 0x02000000);
}

TEST_CASE("A64 owner synchronously retires a peer's data and linked code translations", "[a64][system][tlbi]") {
    using namespace Dynarmic;
    TlbTestEnv env;
    env.code_mem.resize(1024, 0x14000000);
    env.code_mem[0] = 0x14000008; // B 0x20
    env.code_mem[8] = 0xf9400020; // LDR x0,[x1]
    env.code_mem[9] = 0xf9000022; // STR x2,[x1]
    env.code_mem[10] = 0xd2800023; // MOV x3,#1
    env.sys.tlb = &env.tlb;
    env.sys.sctlr_el1 = 1;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetRegister(1, env.user_page);
    jit.SetRegister(2, 42);
    const auto run = [&](u32 el) {
        jit.SetPstate(el);
        jit.SetPC(0);
        env.ticks_left = 10;
        jit.Run();
    };
    for (u32 el : {0u, 5u}) {
        run(el);
        run(el);
        REQUIRE(jit.GetRegister(0) == 42);
        REQUIRE(jit.GetRegister(3) == 1);
    }
    const auto reads = env.reads;
    const auto writes = env.writes;
    const auto fetches = env.fetches;
    const auto before = env.sys.translation_generation;
    // Keep both old physical pages alive so stale direct links or TLB entries
    // still lead to valid, observably wrong memory.
    auto alternate_code = env.code_mem;
    alternate_code[10] = 0xd2800043; // MOV x3,#2
    env.code_mem.swap(alternate_code);
    std::array<u8, 4096> replacement{};
    replacement[0] = 77;
    env.data_page = replacement.data();
    jit.SetRegister(2, 99);
    jit.HaltExecution(HaltReason::UserDefined1);
    jit.InvalidateSystemTranslations();
    REQUIRE(env.tlb.generation == before + 1);
    REQUIRE(env.sys.translation_generation == before + 1);
    jit.Pretranslate(0); // The peer can acknowledge before any further Run().
    REQUIRE(env.fetches > fetches);
    jit.SetPC(0);
    REQUIRE(jit.Run() == HaltReason::UserDefined1);
    REQUIRE(jit.GetPC() == 0);
    run(5);
    REQUIRE(jit.GetRegister(0) == 77);
    REQUIRE(jit.GetRegister(3) == 2);
    run(0);
    REQUIRE(jit.GetRegister(0) == 99);
    REQUIRE(jit.GetRegister(3) == 2);
    REQUIRE(env.reads == reads + 2);
    REQUIRE(env.writes == writes + 2);
    REQUIRE(replacement[0] == 99);
    REQUIRE(env.data[0] == 42);
}

TEST_CASE("A64 HVC exits at EL1 and vectors at EL0", "[a64][system]") {
    using namespace Dynarmic;
    SystemTestEnv env;
    env.code_mem = {0xd4024682, 0x14000000}; // HVC #0x1234; B .
    A64::UserConfig config{};
    config.callbacks = &env;
    config.system = &env.sys;
    config.check_halt_on_memory_access = true;
    A64::Jit jit(config);
    env.cpu = &jit;
    env.ticks_left = 1;
    REQUIRE(Has(jit.Step(), HaltReason::Hypercall));
    REQUIRE(env.sys.hypercall_imm == 0x1234);
    REQUIRE(jit.GetPC() == 4);
    jit.SetPC(0);
    jit.SetPstate(0);
    env.ticks_left = 1;
    REQUIRE_FALSE(Has(jit.Step(), HaltReason::Hypercall));
    REQUIRE(env.sys.elr_el1 == 0);
    REQUIRE(env.sys.esr_el1 == 0x02000000);
    REQUIRE(jit.GetPC() == 0x400);
}

TEST_CASE("A64 system WFE honors the configured hint callback", "[a64][system]") {
    using namespace Dynarmic;
    struct HintEnv final : SystemTestEnv {
        std::optional<A64::Exception> event;
        u64 event_pc = 0;
        void ExceptionRaised(u64 pc, A64::Exception exception) override {
            event = exception;
            event_pc = pc;
        }
    };
    for (bool hook : {false, true}) {
        CAPTURE(hook);
        HintEnv env;
        constexpr u64 start = 0x4000;
        env.code_mem_start_address = start;
        env.code_mem = {0xd503205f, 0x91000400}; // WFE; ADD x0,x0,#1
        A64::UserConfig config{};
        config.callbacks = &env;
        config.system = &env.sys;
        config.check_halt_on_memory_access = true;
        config.hook_hint_instructions = hook;
        A64::Jit jit(config);
        jit.SetPC(start);
        env.ticks_left = 1;
        jit.Step();
        REQUIRE(jit.GetPC() == start + 4);
        REQUIRE(env.event.has_value() == hook);
        if (hook) {
            REQUIRE(*env.event == A64::Exception::WaitForEvent);
            REQUIRE(env.event_pc == start);
        }
        env.ticks_left = 1;
        jit.Step();
        REQUIRE(jit.GetRegister(0) == 1);
    }
}

namespace {
class FetchContextEnv : public SystemTestEnv {
public:
    static constexpr u64 target = 0x2000;
    static constexpr u64 vectors = 0xffff'ffff'ffff'8000;
    std::map<u64, u32> instructions;
    std::map<u64, unsigned> fetches;
    bool mapped = true;
    bool privileged = false;
    unsigned execute_faults = 0;

    Dynarmic::A64::UserConfig config() {
        Dynarmic::A64::UserConfig result{};
        result.callbacks = this;
        result.system = &sys;
        result.system_split_ttbr = true;
        result.check_halt_on_memory_access = true;
        sys.sctlr_el1 = 1;
        sys.tcr_el1 = 16 | (16u << 16);
        sys.vbar_el1 = vectors;
        instructions[vectors + 0x400] = 0xd69f03e0; // ERET to the faulting EL0 instruction.
        return result;
    }

    std::optional<u32> MemoryReadCode(u64 pc) override {
        ++fetches[pc];
        if (pc == target) {
            if (!mapped || (privileged && !(cpu->GetPstate() & 4))) return std::nullopt;
            return sys.ttbr0_el1 ? 0xd2800041u : 0xd2800021u; // MOV x1,#2 or #1
        }
        if (auto it = instructions.find(pc); it != instructions.end()) return it->second;
        return 0x14000000; // End the block with B .
    }

    void ExceptionRaised(u64 pc, Dynarmic::A64::Exception exception) override {
        if (exception != Dynarmic::A64::Exception::NoExecuteFault) {
            A64TestEnv::ExceptionRaised(pc, exception);
            return;
        }
        ++execute_faults;
        cpu->SetPC(pc);
        const u32 syndrome = (cpu->GetPstate() & 4) ? 0x86000000u : 0x82000000u;
        sys.data_abort = {pc, syndrome | (mapped ? 15u : 7u)};
        cpu->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
    }

    void run(u64 pc) {
        cpu->SetPC(pc);
        ticks_left = 12;
        cpu->Run();
    }

    void step(u64 pc) {
        cpu->SetPC(pc);
        ticks_left = 1;
        cpu->Step();
    }
};
} // namespace

TEST_CASE("A64 warmed privileged code is denied after ERET to the same VA at EL0", "[a64][system]") {
    using namespace Dynarmic;
    FetchContextEnv env;
    A64::Jit jit(env.config());
    env.cpu = &jit;
    env.privileged = true;
    jit.SetPstate(5);
    env.run(env.target);
    REQUIRE(jit.GetRegister(1) == 1);
    const auto privileged_fetches = env.fetches[env.target];
    env.run(env.target);
    REQUIRE(env.fetches[env.target] == privileged_fetches);

    // A round trip through an unrelated EL0 block must retain this EL1 translation.
    constexpr u64 user_svc = 0x6000;
    env.instructions[user_svc] = 0xd4001001; // SVC #0x80
    env.sys.spsr_el1 = 0;
    env.sys.elr_el1 = user_svc;
    env.step(env.vectors + 0x400);
    REQUIRE(jit.GetPC() == user_svc);
    env.step(jit.GetPC());
    REQUIRE(env.sys.esr_el1 == 0x56000080);
    env.run(env.target);
    REQUIRE(env.fetches[env.target] == privileged_fetches);

    env.sys.spsr_el1 = 0;
    env.sys.elr_el1 = env.target;
    env.step(env.vectors + 0x400);
    REQUIRE((jit.GetPstate() & 15) == 0);
    REQUIRE(jit.GetPC() == env.target);
    jit.SetRegister(1, 0xcafe);
    env.run(jit.GetPC());
    REQUIRE(env.execute_faults == 1);
    REQUIRE(env.sys.elr_el1 == env.target);
    REQUIRE(env.sys.far_el1 == env.target);
    REQUIRE(env.sys.esr_el1 == 0x8200000f);
    REQUIRE(jit.GetPC() == env.vectors + 0x400);
    REQUIRE(jit.GetRegister(1) == 0xcafe);
}

TEST_CASE("A64 TTBR0 remap repatches a warmed branch from retained upper code", "[a64][system]") {
    using namespace Dynarmic;
    FetchContextEnv env;
    constexpr u64 upper = 0xffff'ffff'ffff'e000;
    constexpr u64 lower = 0x1000;
    env.instructions[upper] = 0x14000c00; // B 0x1000, across the address wrap.
    env.instructions[lower] = 0x14000400; // B 0x2000.
    env.instructions[upper + 0x100] = 0xd5182007; // MSR TTBR0_EL1,x7.
    auto config = env.config();
    SECTION("eager lower flush") {}
    SECTION("per-EL tracking includes the linked EL1 destination") { config.system_track_lower_ttbr0 = true; }
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetPstate(5);
    env.run(upper);
    REQUIRE(jit.GetRegister(1) == 1);
    const auto hot_fetches = env.fetches;
    env.run(upper);
    REQUIRE(env.fetches == hot_fetches);

    jit.SetRegister(7, 0x4000);
    env.step(upper + 0x100);
    REQUIRE(env.sys.ttbr0_el1 == 0x4000);
    jit.SetRegister(1, 0);
    env.run(upper);
    REQUIRE(jit.GetRegister(1) == 2);
    REQUIRE(env.fetches[upper] == hot_fetches.at(upper));
    REQUIRE(env.fetches[lower] > hot_fetches.at(lower));
    REQUIRE(env.fetches[env.target] > hot_fetches.at(env.target));
}

TEST_CASE("A64 lower VA TLBI invalidates both ELs and preserves unrelated upper code", "[a64][system]") {
    using namespace Dynarmic;
    struct LeafEnv : FetchContextEnv {
        bool remapped = false;
        std::optional<u32> MemoryReadCode(u64 pc) override {
            auto word = FetchContextEnv::MemoryReadCode(pc);
            if (word && pc == target && remapped) return 0xd2800041; // MOV x1,#2
            return word;
        }
    } env;
    constexpr u64 upper = 0xffff'ffff'ffff'e000;
    env.instructions[upper] = 0x14001000; // B 0x2000, a link from retained code.
    constexpr u64 maintenance = upper + 0x100;
    // Invalidate a different 4 KiB page in the same old 1 GiB block as target.
    u64 operand = (u64{0x1234} << 48) | (0x1fffe000 >> 12);
    u32 insn = 0xd5088327; // TLBI VAE1IS,x7
    auto config = env.config();
    bool keep_upper = false;
    bool remote_lower = false;
    bool pending_full = false;
    SECTION("VAE1IS") { keep_upper = true; }
    SECTION("VALE1IS") { insn = 0xd50883a7; keep_upper = true; }
    SECTION("VAAE1IS") { insn = 0xd5088367; operand &= (u64{1} << 44) - 1; keep_upper = true; }
    SECTION("VAALE1IS") { insn = 0xd50883e7; operand &= (u64{1} << 44) - 1; keep_upper = true; }
    SECTION("VAAE1IS with reserved ASID bits") { insn = 0xd5088367; }
    SECTION("peer covers every eligible lower address") { remote_lower = true; keep_upper = true; }
    SECTION("peer with narrower TTBR0 window") { remote_lower = true; env.sys.tcr_el1 += 1; }
    SECTION("peer with different TTBR0 granule") { remote_lower = true; env.sys.tcr_el1 |= 1u << 14; }
    SECTION("peer with disabled MMU") { remote_lower = true; env.sys.sctlr_el1 = 0; }
    SECTION("peer without split contract") { remote_lower = true; config.system_split_ttbr = false; }
    SECTION("peer already has a pending full clear") { remote_lower = true; pending_full = true; }
    SECTION("upper VA") { operand |= (u64{1} << 44) - (u64{1} << 36); }
    SECTION("noncanonical lower VA") { operand |= u64{1} << 39; }
    SECTION("generic callbacks") { config.system_split_ttbr = false; }
    SECTION("ASIDE1IS") { insn = 0xd5088347; operand &= u64{0xffff} << 48; }
    SECTION("IALLUIS") { insn = 0xd508711f; }
    env.instructions[maintenance] = insn;

    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetPstate(0);
    env.run(env.target);
    REQUIRE(jit.GetRegister(1) == 1);
    jit.SetPstate(5);
    env.run(upper);
    REQUIRE(jit.GetRegister(1) == 1);
    const unsigned upper_fetches = env.fetches.at(upper);
    env.run(upper);
    REQUIRE(env.fetches.at(upper) == upper_fetches);

    // The replaced leaf has new instructions and no EL0 execute permission.
    env.remapped = true;
    env.privileged = true;
    const auto gen = env.sys.translation_generation;
    jit.SetRegister(7, operand);
    if (remote_lower) {
        if (pending_full) jit.ClearCache();
        REQUIRE(jit.InvalidateSystemTranslationsForLowerVA() == keep_upper);
    } else {
        env.step(maintenance);
        if (insn != 0xd508711f) REQUIRE(env.sys.tlbi_lower_va == keep_upper);
    }
    REQUIRE(env.sys.translation_generation == gen + (insn != 0xd508711f));
    jit.SetRegister(1, 0);
    env.run(upper);
    REQUIRE(jit.GetRegister(1) == 2);
    REQUIRE((env.fetches.at(upper) == upper_fetches) == keep_upper);
    jit.SetRegister(1, 0xcafe);
    jit.SetPstate(0);
    env.run(env.target);
    REQUIRE(env.execute_faults == 1);
    REQUIRE(env.sys.elr_el1 == env.target);
    REQUIRE(env.sys.esr_el1 == 0x8200000f);
    REQUIRE(jit.GetRegister(1) == 0xcafe);
}

TEST_CASE("A64 lower page TLBI preserves sibling code only with proven fetch granularity", "[a64][system][tlbi]") {
    using namespace Dynarmic;
    constexpr u64 target = 0x4ffc; // Last instruction on one page.
    constexpr u64 sibling = 0x5000;
    constexpr u64 branch = 0x8000;
    constexpr u64 maintenance = FetchContextEnv::vectors + 0x1000;
    struct PageEnv final : FetchContextEnv {
        bool coarse = false;
        std::optional<u32> MemoryReadCode(u64 pc) override {
            if (coarse && pc == sibling) sys.lower_fetch_may_span_pages = true;
            return FetchContextEnv::MemoryReadCode(pc);
        }
    } env;
    auto config = env.config();
    config.system_precise_lower_tlbi = true;
    config.system_track_lower_ttbr0 = true;
    A64::SystemTlb tlb;
    env.sys.tlb = &tlb;
    bool peer = false, precise = true, pending_full = false, pending_range = false, switch_asid = false;
    u64 remote_page = target & ~u64{4095};
    u64 entry = branch;
    u32 insn = 0xd50883a7; // TLBI VALE1IS,x7
    SECTION("local last-level VA") {}
    SECTION("local non-shareable VA") { insn = 0xd5088727; }
    SECTION("peer") { peer = true; }
    SECTION("peer with a narrower TTBR0 window covering the operand") { peer = true; env.sys.tcr_el1 += 1; }
    SECTION("tagged instruction alias") {
        env.sys.tcr_el1 |= u64{1} << 37; // TBI0, TBID0 clear.
        entry = target | 0xab00'0000'0000'0000;
    }
    SECTION("coarse old mapping replaced with a plain page") { env.coarse = true; precise = false; }
    SECTION("peer with an old contiguous or coarse fetch") { env.coarse = true; precise = false; peer = true; }
    SECTION("callback without provenance contract") { config.system_precise_lower_tlbi = false; precise = false; }
    SECTION("pending full clear on peer dominates precise request") { pending_full = peer = true; precise = false; }
    SECTION("pending independent range on peer") { pending_range = peer = true; }
    SECTION("partial invalidation preserves the retained EL0 root and ASID") { switch_asid = true; }
    SECTION("noncanonical peer operand") { remote_page |= u64{1} << 52; peer = true; precise = false; }
    SECTION("unaligned peer operand") { remote_page++; peer = true; precise = false; }

    env.instructions[branch] = 0x17fff3ff;      // B 0x4ffc
    env.instructions[target] = 0xd2800021;      // MOV x1,#1, then fall through the page boundary.
    env.instructions[sibling] = 0xd2800042;     // MOV x2,#2
    env.instructions[maintenance] = insn;
    A64::Jit jit(config);
    env.cpu = &jit;
    for (auto ps : {0u, 5u}) {
        jit.SetPstate(ps);
        env.run(entry);
        REQUIRE(jit.GetRegister(1) == 1);
        REQUIRE(jit.GetRegister(2) == 2);
    }
    const auto hot = env.fetches.at(sibling);
    // The new descriptors are ordinary pages even if an old fetch was coarse.
    env.coarse = false;
    env.instructions[target] = 0xd2800061; // MOV x1,#3
    if (!precise || pending_range) env.instructions[sibling] = 0xd2800082; // MOV x2,#4
    const auto gen = env.sys.translation_generation;
    if (peer) {
        if (pending_full) jit.ClearCache();
        if (pending_range) jit.InvalidateCacheRange(sibling, 4);
        REQUIRE(jit.InvalidateSystemTranslationsForLowerPage(remote_page) == precise);
    } else {
        jit.SetRegister(7, (u64{0x1234} << 48) | (target >> 12));
        env.step(maintenance);
        REQUIRE(env.sys.tlbi_lower_va);
        REQUIRE(env.sys.tlbi_va == (target & ~u64{4095}));
    }
    REQUIRE(env.sys.translation_generation > gen);
    REQUIRE(tlb.generation == env.sys.translation_generation);
    REQUIRE_FALSE(env.sys.lower_fetch_may_span_pages);
    if (switch_asid) {
        // Enter a different ASID before re-fetching any lower block. The
        // surviving EL0 sibling still belongs to the first TTBR0.
        env.instructions[sibling] = 0xd2800082;
        env.instructions[maintenance + 4] = 0xd5182007; // MSR TTBR0_EL1,x7
        jit.SetRegister(7, u64{1} << 48);
        env.step(maintenance + 4);
        jit.SetPstate(0);
        env.run(sibling);
        REQUIRE(jit.GetRegister(2) == 4);
        REQUIRE(env.fetches.at(sibling) > hot);
        return;
    }
    for (auto ps : {0u, 5u}) {
        jit.SetPstate(ps);
        jit.SetRegister(1, 0);
        jit.SetRegister(2, 0);
        env.run(entry);
        REQUIRE(jit.GetRegister(1) == 3);
        REQUIRE(jit.GetRegister(2) == (precise && !pending_range ? 2 : 4));
    }
    REQUIRE((env.fetches.at(sibling) == hot) == (precise && !pending_range));
}

TEST_CASE("A64 EL0 lower code survives a temporary EL1 TTBR0 but honors ASID and TLBI", "[a64][system]") {
    using namespace Dynarmic;
    constexpr u64 first = (u64{1} << 48) | 0x4000;
    constexpr u64 second = (u64{2} << 48) | 0x4000; // only the ASID changes
    constexpr u64 spare = 0x8000;                    // EL1's temporary invalid_ttep
    constexpr u64 switch_root = FetchContextEnv::vectors + 0x1000;
    constexpr u64 tlbi = switch_root + 4;
    constexpr u64 user_branch = 0x6000;
    constexpr u64 user_svc = user_branch + 4;
    struct RootEnv : FetchContextEnv {
        u32 instruction = 0xd2800021; // MOV x1,#1
        std::optional<u32> MemoryReadCode(u64 pc) override {
            if (pc != target) return FetchContextEnv::MemoryReadCode(pc);
            ++fetches[pc];
            if (sys.ttbr0_el1 == spare) return std::nullopt;
            return instruction;
        }
    } env;
    auto config = env.config();
    config.system_track_lower_ttbr0 = true;
    A64::SystemTlb soft_tlb;
    env.sys.tlb = &soft_tlb;
    env.instructions[switch_root] = 0xd5182007; // MSR TTBR0_EL1,x7
    env.instructions[tlbi] = 0xd50883a7;        // TLBI VALE1IS,x7
    env.instructions[user_branch] = 0xd61f0180; // BR x12
    env.instructions[user_svc] = 0xd4001001;
    A64::Jit jit(config);
    env.cpu = &jit;
    jit.SetRegister(12, env.target);
    const auto set_root = [&](u64 root) {
        jit.SetRegister(7, root);
        env.step(switch_root);
        REQUIRE(env.sys.ttbr0_el1 == root);
        REQUIRE(soft_tlb.generation == env.sys.translation_generation);
    };
    const auto user_run = [&](unsigned expected) {
        env.sys.spsr_el1 = 0;
        env.sys.elr_el1 = user_branch;
        env.step(env.vectors + 0x400); // ERET
        jit.SetRegister(1, 0);
        env.run(user_branch);          // indirect dispatch into warmed lower code
        REQUIRE(jit.GetRegister(1) == expected);
        env.step(user_svc);            // SVC into EL1
        REQUIRE((jit.GetPstate() & 15) == 5);
    };

    jit.SetPstate(5);
    set_root(first);
    user_run(1);
    const auto hot_fetches = env.fetches.at(env.target);
    set_root(spare);
    set_root(first);
    user_run(1);
    REQUIRE(env.fetches.at(env.target) == hot_fetches);

    SECTION("EL0 entering an unmapped temporary root takes a fetch fault") {
        set_root(spare);
        env.mapped = false;
        env.sys.elr_el1 = env.target;
        env.sys.spsr_el1 = 0;
        env.step(env.vectors + 0x400);
        env.run(env.target);
        REQUIRE(env.execute_faults == 1);
        REQUIRE(env.sys.elr_el1 == env.target);
        REQUIRE(env.sys.esr_el1 == 0x82000007);
        return;
    }
    SECTION("ASID switch and explicit invalidation of the inactive mapping") {}

    env.instruction = 0xd2800041; // MOV x1,#2: the second ASID has different code
    set_root(second);
    user_run(2);
    const auto second_fetches = env.fetches.at(env.target);
    REQUIRE(second_fetches > hot_fetches);

    set_root(spare);
    env.instruction = 0xd2800061; // the inactive address space's mapping changes
    jit.SetRegister(7, (second & (u64{0xffff} << 48)) | (env.target >> 12));
    env.step(tlbi);
    set_root(second);
    user_run(3);
    REQUIRE(env.fetches.at(env.target) > second_fetches);
}

TEST_CASE("A64 demand-resolved instruction page retries without replaying a block prefix", "[a64][system]") {
    using namespace Dynarmic;
    FetchContextEnv env;
    constexpr u64 prefix = FetchContextEnv::target - 4;
    env.instructions[prefix] = 0x91000400; // ADD x0,x0,#1, the last word of the preceding page.
    env.mapped = false;
    A64::Jit jit(env.config());
    env.cpu = &jit;
    jit.SetPstate(0);
    env.run(prefix);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.execute_faults == 1);
    REQUIRE(env.sys.elr_el1 == env.target);
    REQUIRE(env.sys.esr_el1 == 0x82000007);

    // Retry once while still unmapped to compile a fault at the page entry itself.
    env.step(env.vectors + 0x400);
    REQUIRE(jit.GetPC() == env.target);
    env.run(jit.GetPC());
    REQUIRE(env.execute_faults == 2);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.sys.elr_el1 == env.target);

    env.mapped = true;
    env.step(env.vectors + 0x400);
    REQUIRE(jit.GetPC() == env.target);
    env.run(jit.GetPC());
    REQUIRE(jit.GetRegister(1) == 1);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.execute_faults == 2);

    // The old translation that began on the preceding page must work again too.
    jit.SetRegister(1, 0);
    env.run(prefix);
    REQUIRE(jit.GetRegister(0) == 2);
    REQUIRE(jit.GetRegister(1) == 1);
    REQUIRE(env.execute_faults == 2);
}

TEST_CASE("A64 pretranslated missing code can become executable before first entry", "[a64][system]") {
    using namespace Dynarmic;
    FetchContextEnv env;
    A64::Jit jit(env.config());
    env.cpu = &jit;
    env.mapped = false;
    jit.Pretranslate(env.target);
    REQUIRE(env.fetches[env.target] > 0);
    env.mapped = true;
    jit.SetPC(env.target);
    env.ticks_left = 12;
    if (Has(jit.Run(), HaltReason::CacheInvalidation)) {
        REQUIRE(jit.GetPC() == env.target);
        env.run(env.target);
    }
    REQUIRE(jit.GetRegister(1) == 1);
    REQUIRE(env.execute_faults == 0);
}

TEST_CASE("A64 physical IR reuses relative links across virtual aliases and a page boundary", "[a64][system][physical-ir]") {
    using namespace Dynarmic;
    struct Cache final : A64::PhysicalIRCache {
        using Key = std::tuple<u64, u64, u64, u64>;
        std::map<Key, std::vector<u8>> records;
        std::map<u64, unsigned> hits;
        u64 last_pa{};
        static Key as_tuple(const A64::PhysicalIRKey& k) {
            return {k.guest_pa, k.location, k.pac_profile, k.page_mode};
        }
        A64::IRCacheSource Lookup(const A64::PhysicalIRKey& key, std::vector<u8>& out) override {
            last_pa = key.guest_pa;
            const auto it = records.find(as_tuple(key));
            if (it == records.end()) return A64::IRCacheSource::Miss;
            out = it->second;
            return A64::IRCacheSource::Memory;
        }
        void Store(const A64::PhysicalIRKey& key, const std::vector<u8>& in) override {
            records[as_tuple(key)] = in;
        }
        void Hit(A64::IRCacheSource) override { ++hits[last_pa]; }
        void InvalidatePage(u64) override {}
    } cache;
    struct FetchEnv final : SystemTestEnv {
        std::map<u64, std::vector<size_t>> reads;
    } env;
    env.code_mem.resize(2048);
    env.code_mem[1023] = 0x91000400; // ADD X0,X0,#1; falls through the page boundary
    env.code_mem[1024] = 0x14000002; // B +8
    env.code_mem[1025] = 0xd4200000; // BRK if a link is rebased incorrectly
    env.code_mem[1026] = 0x10000001; // ADR X1,.
    env.code_mem[1027] = 0xd4000002; // HVC #0
    A64::UserConfig config{};
    config.system = &env.sys;
    config.callbacks = &env;
    config.check_halt_on_memory_access = true;
    config.physical_ir_cache = &cache;
    config.physical_ir_fetch = [](A64::UserCallbacks* cb, u64 va, A64::PhysicalIRKey& key, u8* out, size_t size) {
        auto& e = *static_cast<FetchEnv*>(cb);
        if (va < e.code_mem_start_address || va - e.code_mem_start_address >= 8192) return false;
        key.guest_pa = va - e.code_mem_start_address;
        e.reads[key.guest_pa].push_back(size);
        std::memcpy(out, e.code_mem.data() + key.guest_pa / 4, size);
        return true;
    };
    const auto run = [&](u64 alias) {
        env.code_mem_start_address = alias;
        A64::Jit jit(config);
        env.cpu = &jit;
        jit.SetPC(alias + 4092);
        env.ticks_left = 10;
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
        REQUIRE(jit.GetRegister(0) == 1);
        REQUIRE(jit.GetRegister(1) == alias + 4104);
        REQUIRE(jit.GetPC() == alias + 4112);
    };
    run(0x20000);
    run(0x80000);
    CHECK(cache.hits[4092] == 1);
    CHECK(cache.hits[4096] == 1);
    CHECK(cache.hits[4104] == 0); // the ADR/HVC record needs its generating PC
    CHECK(env.reads[4096] == std::vector<size_t>{128, 128});

    // An instruction changed beyond the short prefix must retire a long record
    // even when it came from another process and has no live invalidation tag.
    std::fill_n(env.code_mem.begin(), 64, 0x91000400);
    env.code_mem[64] = 0xd4000002;
    const auto run_long = [&](u64 expected) {
        A64::Jit jit(config);
        env.cpu = &jit;
        jit.SetPC(env.code_mem_start_address);
        env.ticks_left = 100;
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
        REQUIRE(jit.GetRegister(0) == expected);
        REQUIRE(jit.GetPC() == env.code_mem_start_address + 260);
    };
    run_long(64);
    run_long(64);
    CHECK(cache.hits[0] == 1);
    env.code_mem[55] = 0x91000800; // ADD X0,X0,#2
    run_long(65);
    CHECK(cache.hits[0] == 1);
    CHECK(env.reads[0] == std::vector<size_t>{128, 4096, 128, 4096, 128, 4096});
}

TEST_CASE("A64 private native replay validates retired branch and return targets", "[a64][system][physical-ir]") {
    using namespace Dynarmic;
    struct Cache final : A64::PhysicalIRCache {
        size_t lookups = 0;
        u64 replays = 0;
        std::map<u64, std::vector<A64::NativeReuse>> observed;
        A64::IRCacheSource Lookup(const A64::PhysicalIRKey&, std::vector<u8>&) override {
            ++lookups;
            return A64::IRCacheSource::Miss;
        }
        void Store(const A64::PhysicalIRKey&, const std::vector<u8>&) override {}
        void Hit(A64::IRCacheSource) override {}
        void InvalidatePage(u64) override {}
        void NativeReplays(u64 hits) override { replays += hits; }
        void ObserveReemission(const A64::PhysicalIRKey& key, u64, A64::NativeReuse reuse) override {
            observed[key.guest_pa].push_back(reuse);
        }
    } cache;
    struct Env final : SystemTestEnv {
        u64 pa_base = 0, pac = 0, mode = 0;
        bool deny_target = false;
        std::optional<u32> MemoryReadCode(u64 va) override {
            if (deny_target && va == 64) return {};
            return SystemTestEnv::MemoryReadCode(va);
        }
        void ExceptionRaised(u64 va, A64::Exception e) override {
            REQUIRE(e == A64::Exception::NoExecuteFault);
            sys.data_abort = {va, 0x8600000f};
            cpu->HaltExecution(HaltReason::MemoryAbort);
        }
    } env;
    env.code_mem.resize(1024);
    env.code_mem[0] = 0x94000010; // BL 64
    env.code_mem[1] = 0x91000400; // return site: ADD X0,#1; HVC
    env.code_mem[2] = 0xd4000002;
    env.code_mem[16] = 0x91000800; // callee: ADD X0,#2; RET
    env.code_mem[17] = 0xd65f03c0;
    A64::UserConfig conf{};
    conf.callbacks = &env;
    conf.system = &env.sys;
    conf.check_halt_on_memory_access = true;
    conf.physical_ir_cache = &cache;
    conf.physical_ir_fetch = [](A64::UserCallbacks* cb, u64 va, A64::PhysicalIRKey& key, u8* out, size_t size) {
        auto& e = *static_cast<Env*>(cb);
        if (va >= 4096 || size > 4096 - va || (e.deny_target && va == 64)) return false;
        key.guest_pa = e.pa_base + va;
        key.pac_profile = e.pac;
        key.page_mode = e.mode;
        std::memcpy(out, reinterpret_cast<const u8*>(e.code_mem.data()) + va, size);
        return true;
    };
    {
        A64::Jit jit(conf);
        env.cpu = &jit;
        const auto run = [&] {
            jit.SetPC(0);
            jit.SetRegister(0, 0);
            env.ticks_left = 32;
            return jit.Run();
        };
        const auto expect = [&](u64 value) {
            REQUIRE(Has(run(), HaltReason::Hypercall));
            REQUIRE(jit.GetRegister(0) == value);
        };
        expect(3);
        expect(3); // Warm the direct BL and its RSB return site.
        const size_t compiled = cache.lookups;
        REQUIRE(compiled == 3);
        for (unsigned i = 0; i < 16; ++i) {
            jit.InvalidateSystemTranslations();
            expect(3);
        }
        REQUIRE(cache.lookups == compiled);
        REQUIRE(cache.observed.empty()); // All three blocks stayed in the native replay set.

        SECTION("changed bytes at a direct link target") {
            env.code_mem[16] = 0x91001000; // ADD X0,#4
            jit.InvalidateSystemTranslations();
            expect(5);
            REQUIRE(cache.lookups == compiled + 1);
        }
        SECTION("changed bytes at a return target after range invalidation") {
            env.code_mem[1] = 0x91000c00; // ADD X0,#3
            jit.InvalidateCacheRange(4, 4);
            expect(5);
            REQUIRE(cache.lookups == compiled + 1);
        }
        SECTION("identical bytes at a different PA, PAC profile or page mode") {
            for (u64* field : {&env.pa_base, &env.pac, &env.mode}) {
                const auto before = cache.lookups;
                *field += 4096;
                jit.InvalidateSystemTranslations();
                expect(3);
                REQUIRE(cache.lookups == before + compiled);
            }
        }
        SECTION("execute permission revoked at a linked target") {
            env.deny_target = true;
            jit.InvalidateSystemTranslations();
            run();
            REQUIRE(env.sys.far_el1 == 64);
            REQUIRE(env.sys.esr_el1 == 0x8600000f);
            REQUIRE(jit.GetRegister(0) == 0);
        }
        SECTION("a hard slab rewind discards all native addresses") {
            jit.ClearCache();
            expect(3);
            REQUIRE(cache.lookups == 2 * compiled);
        }
    }
    REQUIRE(cache.replays >= 3);
}

TEST_CASE("A64 trained direct replay probes only a resident checked target", "[a64][system][physical-ir]") {
    using namespace Dynarmic;
    struct Cache final : A64::PhysicalIRCache {
        std::map<u64, std::vector<u8>> records;
        A64::IRCacheSource Lookup(const A64::PhysicalIRKey& key, std::vector<u8>& out) override {
            const auto it = records.find(key.guest_pa);
            if (it == records.end()) return A64::IRCacheSource::Miss;
            out = it->second;
            return A64::IRCacheSource::Disk;
        }
        A64::IRCacheSource LookupForEmission(const A64::PhysicalIRKey& key, std::vector<u8>& out,
                                              A64::NativeReuse& prior, u64& generation) override {
            prior = A64::NativeReuse::Frequent;
            generation = key.guest_pa + 1;
            return Lookup(key, out);
        }
        void Store(const A64::PhysicalIRKey& key, const std::vector<u8>& data) override { records[key.guest_pa] = data; }
        void Hit(A64::IRCacheSource) override {}
        void InvalidatePage(u64) override {}
    } cache;
    struct Env final : SystemTestEnv {
        bool allow_target = true;
        size_t target_fetches = 0;
    } env;
    env.code_mem.resize(1024);
    env.code_mem[0] = 0x14000010; // B 64
    env.code_mem[16] = 0x91000c00; // ADD X0,X0,#3; HVC
    env.code_mem[17] = 0xd4000002;
    A64::UserConfig conf{};
    conf.callbacks = &env;
    conf.system = &env.sys;
    conf.check_halt_on_memory_access = true;
    conf.physical_ir_cache = &cache;
    conf.physical_ir_probe_successors = true;
    conf.physical_ir_fetch = [](A64::UserCallbacks* cb, u64 va, A64::PhysicalIRKey& key, u8* out, size_t size) {
        auto& env = *static_cast<Env*>(cb);
        if (va == 64) {
            ++env.target_fetches;
            if (!env.allow_target) return false;
        }
        if (va >= 4096 || size > 4096 - va) return false;
        key.guest_pa = va;
        std::memcpy(out, reinterpret_cast<const u8*>(env.code_mem.data()) + va, size);
        return true;
    };
    {
        A64::Jit seed(conf);
        seed.Pretranslate(0);
        seed.Pretranslate(64);
        REQUIRE(cache.records.size() == 2);
    }
    A64::Jit jit(conf);
    env.cpu = &jit;
    jit.Pretranslate(0);
    jit.Pretranslate(64);
    jit.InvalidateSystemTranslations();
    env.target_fetches = 0;
    u64 expected = 3;
    SECTION("links the checked target before running the branch") {
        jit.Pretranslate(0);
        REQUIRE(env.target_fetches == 1);
        jit.Pretranslate(64);
        REQUIRE(env.target_fetches == 1);
    }
    SECTION("a denied probe leaves the target dormant") {
        env.allow_target = false;
        jit.Pretranslate(0);
        REQUIRE(env.target_fetches == 1);
        env.code_mem[16] = 0x91001800; // ADD X0,X0,#6
        env.allow_target = true;
        expected = 6;
    }
    SECTION("a changed target is translated on demand") {
        env.code_mem[16] = 0x91001800;
        jit.Pretranslate(0);
        REQUIRE(env.target_fetches == 1);
        expected = 6;
    }
    SECTION("a selective invalidation retires a prepared target") {
        jit.Pretranslate(0);
        REQUIRE(env.target_fetches == 1);
        env.code_mem[16] = 0x91001800;
        jit.InvalidateCacheRange(64, 4);
        expected = 6;
    }
    jit.SetPC(0);
    jit.SetRegister(0, 0);
    env.ticks_left = 16;
    REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
    REQUIRE(jit.GetRegister(0) == expected);
}

TEST_CASE("A64 replay admission learns late hot blocks and ages trained priors", "[a64][system][physical-ir]") {
    using Dynarmic::A64::NativeReuse;
    using Set = Dynarmic::Backend::X64::NativeReplaySet<unsigned, 1>;
    Set cold, warm;
    for (unsigned tag = 0; tag < 4; ++tag) {
        cold.insert(tag, tag, NativeReuse::Unknown);
        warm.insert(tag, tag, tag == 0 ? NativeReuse::Frequent : NativeReuse::Unknown);
    }
    REQUIRE(cold.insert(4, 4, NativeReuse::Unknown) == Set::Change::Evict);
    REQUIRE(warm.insert(4, 4, NativeReuse::Unknown) == Set::Change::Evict);
    CHECK_FALSE(cold.find(0));
    REQUIRE(warm.find(0));
    for (unsigned tag = 5; tag < 40; ++tag) {
        // A code block first compiled after the set filled can establish
        // its own reuse without any historical score.
        REQUIRE(cold.find(4));
        cold.find(4)->confirm();
        cold.insert(tag, tag, NativeReuse::Unknown);
        warm.insert(tag, tag, NativeReuse::Unknown);
    }
    CHECK(cold.size() == 4);
    CHECK(warm.size() == 4);
    CHECK_FALSE(warm.find(0));
    CHECK(cold.insert(4, 50, NativeReuse::Unknown) == Set::Change::Replace);
    CHECK(cold.find(4)->block == 50);
    cold.clear();
    CHECK_FALSE(cold.find(4));
}

TEST_CASE("A64 replay protects hot sets from scans and admits a new execution phase", "[a64][system][physical-ir]") {
    using Dynarmic::A64::NativeReuse;
    using Set = Dynarmic::Backend::X64::NativeReplaySet<unsigned, 1>;
    Set set;
    for (unsigned tag = 0; tag < 4; ++tag) set.insert(tag, tag, NativeReuse::Frequent);
    for (unsigned tag = 4; tag < 20; ++tag)
        REQUIRE(set.insert(tag, tag, NativeReuse::Unknown) == Set::Change::Bypass);
    for (unsigned tag = 0; tag < 4; ++tag) REQUIRE(set.find(tag));
    REQUIRE(set.insert(20, 20, NativeReuse::Unknown) == Set::Change::Evict);
    REQUIRE(set.size() == 4);
    REQUIRE(set.insert(20, 44, NativeReuse::Unknown) == Set::Change::Replace);
    REQUIRE(set.find(20)->block == 44);
}

TEST_CASE("A64 native replay grows only for distinct verified eviction returns", "[a64][system][physical-ir]") {
    using Dynarmic::A64::NativeReuse;
    struct Saved { u64 record_generation = 0; std::shared_ptr<unsigned> payload; };
    using Set = Dynarmic::Backend::X64::NativeReplaySet<Saved, 4, 16>;
    Set cache;
    // Split each old set evenly between its two possible destinations.
    const auto addresses = [](size_t count) {
        std::vector<std::vector<u64>> buckets(count * 2);
        for (u64 tag = 1; ; ++tag) {
            const auto product = (tag ^ (tag >> 32)) * UINT64_C(0x9e3779b97f4a7c15);
            auto& bucket = buckets[std::rotr(product, 48) & (2 * count - 1)];
            if (bucket.size() < 3) bucket.push_back(tag);
            if (std::all_of(buckets.begin(), buckets.end(), [](const auto& b) { return b.size() == 3; })) break;
        }
        std::vector<std::array<u64, 5>> result(count);
        for (size_t i = 0; i < count; ++i) {
            for (size_t j = 0; j < 5; ++j) result[i][j] = buckets[i + (j % 2) * count][j / 2];
        }
        return result;
    };
    auto put = [&](u64 tag, u64 generation, NativeReuse score) {
        return cache.insert(tag, {generation, std::make_shared<unsigned>(unsigned(tag))}, score);
    };

    SECTION("rehashing preserves live payloads and their replacement age; a slab reset drops all payloads") {
        for (size_t count : {4u, 8u}) {
            const auto tags = addresses(count);
            REQUIRE(cache.capacity() == count * 4);
            for (const auto& bucket : tags)
                for (unsigned i = 0; i < 4; ++i) put(bucket[i], bucket[i], NativeReuse::Repeated);
            // Complete one full eviction and return in the first set.
            put(tags[0][4], tags[0][4], NativeReuse::Repeated);
            REQUIRE_FALSE(cache.find(tags[0][0]));
            put(tags[0][0], tags[0][0], NativeReuse::Repeated);
            REQUIRE(cache.capacity() == count * 4);
            // Create a second pending return. Its destination has a free way
            // after splitting, so every current resident must survive.
            put(tags[1][4], tags[1][4], NativeReuse::Repeated);
            REQUIRE_FALSE(cache.find(tags[1][0]));
            cache.find(tags[2][0])->confirm();
            struct Before { u64 tag; std::weak_ptr<unsigned> payload; unsigned age; };
            std::vector<Before> before;
            for (const auto& bucket : tags)
                for (auto tag : bucket)
                    if (auto slot = cache.find(tag)) before.push_back({tag, slot->block.payload, slot->age});
            put(tags[1][0], tags[1][0], NativeReuse::Repeated);
            REQUIRE(cache.capacity() == count * 8);
            REQUIRE(cache.size() == count * 4 + 1);
            for (const auto& saved : before) {
                auto slot = cache.find(saved.tag);
                REQUIRE(slot);
                CHECK(slot->age == saved.age);
                CHECK(slot->block.payload == saved.payload.lock());
            }
            cache.clear();
            CHECK(cache.empty());
            CHECK(cache.capacity() == count * 8);
            for (const auto& saved : before) {
                CHECK_FALSE(cache.find(saved.tag));
                CHECK(saved.payload.expired());
            }
        }
        // Further verified churn cannot exceed the hard limit.
        for (unsigned pass = 0; pass < 4; ++pass)
            for (const auto& bucket : addresses(16))
                for (auto tag : bucket) put(tag, tag, NativeReuse::Frequent);
        CHECK(cache.capacity() == 64);
        CHECK(cache.size() <= 64);
    }

    SECTION("hard reset cannot carry pressure or victim identities into a new slab") {
        const auto tags = addresses(4);
        const auto fill = [&] {
            for (const auto& bucket : tags)
                for (unsigned i = 0; i < 4; ++i) put(bucket[i], bucket[i], NativeReuse::Repeated);
        };
        fill();
        put(tags[0][4], tags[0][4], NativeReuse::Repeated);
        put(tags[0][0], tags[0][0], NativeReuse::Repeated);
        put(tags[1][4], tags[1][4], NativeReuse::Repeated);
        cache.clear();
        fill();
        put(tags[2][4], tags[2][4], NativeReuse::Repeated);
        put(tags[2][0], tags[2][0], NativeReuse::Repeated);
        CHECK(cache.capacity() == 16);
    }

    SECTION("streams, changed generations, and one contested set do not grow") {
        const auto tags = addresses(4);
        for (unsigned pass = 0; pass < 16; ++pass) {
            for (const auto& bucket : tags) {
                for (auto tag : bucket) put(tag, tag, NativeReuse::Unknown);
            }
        }
        CHECK(cache.capacity() == 16);
        cache.clear();
        u64 generation = 0;
        for (unsigned pass = 0; pass < 16; ++pass) {
            for (const auto& bucket : tags) {
                for (auto tag : bucket) put(tag, ++generation, NativeReuse::Frequent);
            }
        }
        CHECK(cache.capacity() == 16);
        cache.clear();
        for (const auto& bucket : tags)
            for (unsigned i = 0; i < 4; ++i) put(bucket[i], bucket[i], NativeReuse::Repeated);
        for (unsigned pass = 0; pass < 20; ++pass)
            for (auto tag : tags[0]) put(tag, tag, NativeReuse::Frequent);
        CHECK(cache.capacity() == 16);
    }
}

TEST_CASE("A64 re-emission evidence decays for current and trained keys", "[a64][system][physical-ir]") {
    using Dynarmic::A64::NativeReuse;
    using History = Dynarmic::Backend::X64::ReemissionHistory<16, 3>;
    History history;
    REQUIRE(history.observe(1, NativeReuse::Frequent).admission == NativeReuse::Frequent);
    REQUIRE(history.observe(2, NativeReuse::Unknown).publish == NativeReuse::Unknown);
    REQUIRE(history.observe(2, NativeReuse::Unknown).publish == NativeReuse::Unknown);
    REQUIRE(history.observe(2, NativeReuse::Unknown).publish == NativeReuse::Repeated);
    for (unsigned i = 0; i < 64; ++i) history.observe(3, NativeReuse::Unknown);
    REQUIRE(history.observe(1, NativeReuse::Frequent).admission == NativeReuse::Unknown);
    REQUIRE(history.observe(2, NativeReuse::Unknown).admission == NativeReuse::Unknown);
    // A different record generation at the same slot receives no older credit.
    REQUIRE(history.observe(19, NativeReuse::Unknown).admission == NativeReuse::Unknown);
}

TEST_CASE("A64 records only byte-checked IR emissions across native slab resets", "[a64][system][physical-ir]") {
    using namespace Dynarmic;
    using A64::NativeReuse;
    struct Cache final : A64::PhysicalIRCache {
        std::vector<u8> record;
        std::vector<std::pair<u64, NativeReuse>> observed;
        u64 generation = 0;
        A64::IRCacheSource Lookup(const A64::PhysicalIRKey&, std::vector<u8>& copy) override {
            copy = record;
            return record.empty() ? A64::IRCacheSource::Miss : A64::IRCacheSource::Memory;
        }
        A64::IRCacheSource LookupForEmission(const A64::PhysicalIRKey& key, std::vector<u8>& copy,
                                              NativeReuse& reuse, u64& id) override {
            id = generation;
            reuse = NativeReuse::Unknown;
            return Lookup(key, copy);
        }
        void Store(const A64::PhysicalIRKey&, const std::vector<u8>& next) override {
            ++generation;
            record = next;
        }
        void ObserveReemission(const A64::PhysicalIRKey&, u64 id, NativeReuse reuse) override {
            observed.emplace_back(id, reuse);
        }
        void Hit(A64::IRCacheSource) override {}
        void InvalidatePage(u64) override {}
    } cache;
    SystemTestEnv env;
    env.code_mem.resize(1024);
    env.code_mem[0] = 0x91000400;
    env.code_mem[1] = 0xd4000002;
    A64::UserConfig conf{};
    conf.callbacks = &env;
    conf.system = &env.sys;
    conf.check_halt_on_memory_access = true;
    conf.physical_ir_cache = &cache;
    conf.physical_ir_fetch = [](A64::UserCallbacks* cb, u64 va, A64::PhysicalIRKey& key, u8* out, size_t size) {
        auto& e = *static_cast<SystemTestEnv*>(cb);
        if (va >= 4096 || size > 4096 - va) return false;
        key.guest_pa = va;
        std::memcpy(out, reinterpret_cast<const u8*>(e.code_mem.data()) + va, size);
        return true;
    };
    A64::Jit jit(conf);
    env.cpu = &jit;
    const auto run = [&](u64 result) {
        jit.ClearCache();
        jit.SetPC(0);
        jit.SetRegister(0, 0);
        env.ticks_left = 8;
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
        REQUIRE(jit.GetRegister(0) == result);
    };
    run(1);
    run(1);
    run(1);
    REQUIRE(cache.generation == 1);
    env.code_mem[0] = 0x91000800; // Old IR can produce neither a hit nor a promotion.
    run(2);
    REQUIRE(cache.generation == 2);
    REQUIRE(cache.observed.empty());
    for (unsigned i = 0; i < 12; ++i) run(2);
    const std::vector<std::pair<u64, NativeReuse>> expected{{2, NativeReuse::Repeated}, {2, NativeReuse::Frequent}};
    REQUIRE(cache.observed == expected);
}

TEST_CASE("A64 trains bounded ordinary memory runs from validated physical bytes", "[a64][system][physical-ir][memory-run]") {
    using namespace Dynarmic;
    using A64::NativeReuse;
    using A64::SystemRun64;
    struct Cache final : A64::PhysicalIRCache {
        std::vector<u8> record;
        NativeReuse prior = NativeReuse::Unknown;
        A64::IRCacheSource source = A64::IRCacheSource::Memory;
        u64 generation = 0;
        A64::IRCacheSource Lookup(const A64::PhysicalIRKey&, std::vector<u8>& copy) override {
            copy = record;
            return copy.empty() ? A64::IRCacheSource::Miss : source;
        }
        A64::IRCacheSource LookupForEmission(const A64::PhysicalIRKey& key, std::vector<u8>& copy,
                                              NativeReuse& reuse, u64& id) override {
            reuse = prior; id = generation;
            return Lookup(key, copy);
        }
        void Store(const A64::PhysicalIRKey&, const std::vector<u8>& bytes) override {
            record = bytes;
            ++generation;
        }
        void Hit(A64::IRCacheSource) override {}
        void InvalidatePage(u64) override {}
    } cache;
    struct Env final : SystemTestEnv { std::vector<SystemRun64> steps; } env;
    env.code_mem.resize(1024);
    const std::array<u32, 4> code{0xf9400024, 0x91000484, 0xf9000424, 0xd4000002};
    std::copy(code.begin(), code.end(), env.code_mem.begin()); // LDR; ADD; STR; HVC
    A64::UserConfig c{};
    c.callbacks = &env; c.system = &env.sys; c.check_halt_on_memory_access = true;
    c.physical_ir_cache = &cache;
    c.physical_ir_fetch = [](A64::UserCallbacks* cb, u64 va, A64::PhysicalIRKey& key, u8* bytes, size_t n) {
        if (va >= 4096 || n > 4096 - va) return false;
        key.guest_pa = va;
        std::memcpy(bytes, reinterpret_cast<const u8*>(static_cast<Env*>(cb)->code_mem.data()) + va, n);
        return true;
    };
    c.system_run64 = [](A64::UserCallbacks* cb, u64 address, u64 value, SystemRun64 step) -> u64 {
        auto& e = *static_cast<Env*>(cb);
        e.steps.push_back(step);
        if (step == SystemRun64::Read || step == SystemRun64::LastRead) return e.MemoryRead64(address);
        e.MemoryWrite64(address, value);
        return 0;
    };
    A64::Jit jit(c);
    env.cpu = &jit;
    constexpr u64 data = 0x10000;
    const auto run = [&](bool grouped) {
        const std::vector<SystemRun64> expected = grouped ? std::vector{SystemRun64::Read, SystemRun64::LastWrite}
                                                          : std::vector<SystemRun64>{};
        env.steps.clear();
        env.MemoryWrite64(data, 41);
        jit.ClearCache(); jit.SetPC(0); jit.SetRegister(1, data);
        env.ticks_left = 20;
        REQUIRE(Has(jit.Run(), HaltReason::Hypercall));
        REQUIRE(env.MemoryRead64(data + 8) == 42);
        REQUIRE(env.steps == expected);
    };
    run(false); // There was no record to validate.
    SECTION("cold evidence requires three re-emissions of the same record") {
        run(false); run(false); run(true);
    }
    SECTION("repeated disk prior uses the same admission rank on its first valid re-emission") {
        cache.prior = NativeReuse::Repeated;
        cache.source = A64::IRCacheSource::Disk;
        run(true);
        // Equivalent arithmetic, different bytes. An old prior cannot train
        // the replacement until the new record itself has been validated.
        env.code_mem[1] = 0x11000484; // ADD W4,W4,#1 (same result for 41).
        run(false);
    }
    SECTION("an architectural barrier ends the candidate run") {
        env.code_mem[1] = 0xd5033bbf; // DMB ISH.
        env.code_mem[2] = 0x91000484;
        env.code_mem[3] = 0xf9000424;
        env.code_mem[4] = 0xd4000002;
        run(false); cache.prior = NativeReuse::Frequent; run(false);
    }
}
