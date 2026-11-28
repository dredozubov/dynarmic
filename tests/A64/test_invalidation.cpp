/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

TEST_CASE("IC line retirement covers crossing blocks and retains adjacent code", "[a64][icache]") {
    using Range = boost::icl::discrete_interval<u64>;
    using Ranges = boost::icl::interval_set<u64>;
    Backend::BlockRangeInformation<u64> index{6};
    for (const u64 start : {0x1010, 0x103c, 0x1048, 0x1080}) {
        index.AddRange(Range::closed(start, start + 7), IR::LocationDescriptor{start});
    }
    auto retired = index.InvalidateRanges(Ranges{Range::closed(0x1040, 0x107f)});
    REQUIRE(retired.size() == 2);
    REQUIRE(retired.count(IR::LocationDescriptor{0x103c}) == 1);
    REQUIRE(retired.count(IR::LocationDescriptor{0x1048}) == 1);
    REQUIRE(index.InvalidateRanges(Ranges{Range::closed(0x1080, 0x10bf)}).count(IR::LocationDescriptor{0x1080}) == 1);
}

TEST_CASE("wide lower shootdowns preserve kernel blocks and find newly compiled user blocks", "[a64][tlbi]") {
    using Range = boost::icl::discrete_interval<u64>;
    using Ranges = boost::icl::interval_set<u64>;
    Backend::BlockRangeInformation<u64> index;
    constexpr u64 user = 0x12345000, kernel = 0xfffffff007004000;
    const Ranges lower{Range::closed(0, (u64{1} << 55) - 1)};
    const auto add = [&](u64 pc) { index.AddRange(Range::closed(pc, pc + 3), IR::LocationDescriptor{pc}); };

    add(kernel);
    REQUIRE(index.InvalidateRanges(lower).empty());
    for (const u64 pc : {user, user + 4096}) {
        add(pc);
        const auto erased = index.InvalidateRanges(lower);
        REQUIRE(erased.size() == 1);
        REQUIRE(erased.count(IR::LocationDescriptor{pc}) == 1);
        REQUIRE(index.InvalidateRanges(lower).empty());
    }
    const auto erased = index.InvalidateRanges(Ranges{Range::closed(kernel, kernel + 3)});
    REQUIRE(erased.count(IR::LocationDescriptor{kernel}) == 1);
}

TEST_CASE("ensure fast dispatch entry is cleared even when a block does not have any patching requirements", "[a64]") {
    A64TestEnv env;

    A64::UserConfig conf{&env};
    A64::Jit jit{conf};

    REQUIRE(conf.HasOptimization(OptimizationFlag::FastDispatch));

    env.code_mem_start_address = 100;
    env.code_mem.clear();
    env.code_mem.emplace_back(0xd2800d80);  // MOV X0, 108
    env.code_mem.emplace_back(0xd61f0000);  // BR X0
    env.code_mem.emplace_back(0xd2800540);  // MOV X0, 42
    env.code_mem.emplace_back(0x14000000);  // B .

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(108, 4);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    env.code_mem[2] = 0xd28008a0;  // MOV X0, 69

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(108, 4);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);

    jit.SetPC(100);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);
}

TEST_CASE("ensure fast dispatch entry is cleared even when a block does not have any patching requirements 2", "[a64]") {
    A64TestEnv env;

    A64::UserConfig conf{&env};
    A64::Jit jit{conf};

    REQUIRE(conf.HasOptimization(OptimizationFlag::FastDispatch));

    env.code_mem.emplace_back(0xd2800100);  // MOV X0, 8
    env.code_mem.emplace_back(0xd61f0000);  // BR X0
    env.code_mem.emplace_back(0xd2800540);  // MOV X0, 42
    env.code_mem.emplace_back(0x14000000);  // B .

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(8, 4);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    env.code_mem[2] = 0xd28008a0;  // MOV X0, 69

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 42);

    jit.InvalidateCacheRange(8, 4);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);

    jit.SetPC(0);
    env.ticks_left = 4;
    jit.Run();
    REQUIRE(jit.GetRegister(0) == 69);
}
