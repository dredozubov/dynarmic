// SPDX-License-Identifier: 0BSD
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Dynarmic::A64 {

enum class MemoryPermission : std::size_t { Read, Write, Execute };

/// Per-vCPU 4 KiB mappings. Memory callbacks may cache one complete host RAM
/// page after checking the requested permission. MMIO and faults are never filled.
/// The backing for a filled page must stay valid until the next invalidation.
struct SystemTlb {
    static constexpr std::size_t sets = 256;
    struct Entry {
        std::uint64_t tag = 0;
        std::uintptr_t addend = 0;
    };
    struct View {
        Entry* entries = nullptr;
        std::uint64_t context = 0;
    };
    std::array<std::array<Entry, sets>, 6> banks{};
    std::array<View, 3> active{};
    std::uint64_t generation = 0;
    std::uint16_t epoch = 0;

    // TTBR (including ASID), TCR, SCTLR, MAIR and TLBI changes advance gen.
    // EL selects the bank. PAN contributes only to privileged data tags.
    void Select(std::uint64_t gen, std::uint32_t pstate) {
        if (generation != gen || epoch == 0) {
            generation = gen;
            if (++epoch == 2048) {
                for (auto& bank : banks) bank.fill({});
                epoch = 1;
            }
        }
        const bool privileged = (pstate & 4) != 0;
        for (std::size_t i = 0; i < active.size(); ++i) {
            const bool pan = privileged && i != 2 && (pstate & (1u << 22));
            active[i] = {banks[3 * privileged + i].data(), std::uint64_t(epoch * 2 + pan)};
        }
    }

    void Fill(std::uint64_t va, MemoryPermission permission, std::uint8_t* host_page) {
        const auto view = active[static_cast<std::size_t>(permission)];
        const auto page = va & ~std::uint64_t{4095};
        view.entries[(va >> 12) & (sets - 1)] = {
            page | view.context, reinterpret_cast<std::uintptr_t>(host_page) - page};
    }

    void InvalidatePage(std::uint64_t va) {
        constexpr std::uint64_t page_bits = 0x00ff'ffff'ffff'f000ULL;
        const auto target = va & page_bits;
        const auto idx = (va >> 12) & (sets - 1);
        for (auto& bank : banks) {
            if ((bank[idx].tag & page_bits) == target) bank[idx] = {};
        }
    }
};

} // namespace Dynarmic::A64
