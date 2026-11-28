/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/a64_translate.h"

#include <type_traits>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/impl/impl.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::A64 {

template<bool bounded>
static auto TranslateImpl(LocationDescriptor descriptor, MemoryReadCodeFuncType memory_read_code,
                          TranslationOptions options, size_t max_instructions)
    -> std::conditional_t<bounded, std::optional<IR::Block>, IR::Block> {
    const bool single_step = descriptor.SingleStepping();
    const bool system = options.system;

    IR::Block block{descriptor};
    TranslatorVisitor visitor{block, descriptor, std::move(options)};

    bool should_continue = true;
    do {
        if constexpr (bounded) {
            if (block.CycleCount() == max_instructions) return std::nullopt;
        }
        const u64 pc = visitor.ir.current_location->PC();

        if (const auto instruction = memory_read_code(pc)) {
            if (auto decoder = Decode<TranslatorVisitor>(*instruction)) {
                should_continue = decoder->get().call(visitor, *instruction);
            } else {
                should_continue = visitor.InterpretThisInstruction();
            }
        } else {
            should_continue = visitor.RaiseException(Exception::NoExecuteFault);
        }

        visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
        block.CycleCount()++;
        // A system block must not speculatively consume instruction permissions
        // or missing mappings on the next page before reaching that page.
        if (system && should_continue && (visitor.ir.current_location->PC() & 4095) == 0) {
            visitor.ir.SetTerm(IR::Term::LinkBlock{*visitor.ir.current_location});
            should_continue = false;
        }
    } while (should_continue && !single_step);

    if (single_step && should_continue) {
        visitor.ir.SetTerm(IR::Term::LinkBlock{*visitor.ir.current_location});
    }

    ASSERT_MSG(block.HasTerminal(), "Terminal has not been set");

    block.SetEndLocation(*visitor.ir.current_location);

    return block;
}

IR::Block Translate(LocationDescriptor descriptor, MemoryReadCodeFuncType read, TranslationOptions options) {
    return TranslateImpl<false>(descriptor, std::move(read), std::move(options), 0);
}

std::optional<IR::Block> TranslatePrefix(LocationDescriptor descriptor, MemoryReadCodeFuncType read,
                                         TranslationOptions options, size_t max_instructions) {
    return TranslateImpl<true>(descriptor, std::move(read), std::move(options), max_instructions);
}

bool TranslateSingleInstruction(IR::Block& block, LocationDescriptor descriptor, u32 instruction) {
    TranslatorVisitor visitor{block, descriptor, {}};

    bool should_continue = true;
    if (auto decoder = Decode<TranslatorVisitor>(instruction)) {
        should_continue = decoder->get().call(visitor, instruction);
    } else {
        should_continue = visitor.InterpretThisInstruction();
    }

    visitor.ir.current_location = visitor.ir.current_location->AdvancePC(4);
    block.CycleCount()++;

    block.SetEndLocation(*visitor.ir.current_location);

    return should_continue;
}

}  // namespace Dynarmic::A64
