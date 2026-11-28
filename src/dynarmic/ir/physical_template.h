// SPDX-License-Identifier: 0BSD
#pragma once

#include <optional>
#include <span>
#include <vector>

#include "dynarmic/ir/basic_block.h"

namespace Dynarmic::IR {

std::vector<u8> EncodePhysicalTemplate(const Block&, std::span<const u8> instructions, u64 options);
std::optional<Block> DecodePhysicalTemplate(LocationDescriptor, std::span<const u8> code, std::span<const u8> record, u64 options, std::vector<Inst*>& references, size_t& source_bytes);

}  // namespace Dynarmic::IR
