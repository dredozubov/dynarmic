// SPDX-License-Identifier: 0BSD
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "dynarmic/interface/A64/physical_ir_cache.h"

namespace Dynarmic::Backend::X64 {

// Four-way re-reference interval prediction. Tags only select candidates.
// The owner checks the execute mapping and bytes before promoting a hit.
template<class Block, size_t SetCount = 8192>
class NativeReplaySet {
    static_assert(std::has_single_bit(SetCount));
    static constexpr unsigned ways = 4;
    static constexpr std::uint8_t oldest = 3;
public:
    struct Entry {
        Block block;
        std::uint8_t age{};
        void confirm() { age = 0; }
    };
    enum class Change { Insert, Replace, Evict };

    Entry* find(std::uint64_t location) {
        if (sets.empty()) return nullptr;
        auto& set = select(location);
        for (unsigned i = 0; i < set.used; ++i)
            if (set.tags[i] == location) return &set.entries[i];
        return nullptr;
    }

    Change insert(std::uint64_t location, Block block, A64::NativeReuse reuse) {
        if (sets.empty()) sets.resize(SetCount);
        auto& set = select(location);
        unsigned slot = 0;
        while (slot < set.used && set.tags[slot] != location) ++slot;
        Change change = Change::Replace;
        if (slot == set.used && set.used < ways) {
            ++set.used;
            ++occupied;
            change = Change::Insert;
        } else if (slot == ways) {
            auto& entries = set.entries;
            const auto max_age = std::max_element(entries.begin(), entries.end(),
                [](const Entry& a, const Entry& b) { return a.age < b.age; })->age;
            for (auto& entry : entries) entry.age += oldest - max_age;
            slot = set.next;
            while (entries[slot].age != oldest) slot = (slot + 1) % ways;
            set.next = (slot + 1) % ways;
            change = Change::Evict;
        }
        set.tags[slot] = location;
        // Two confirmed replays buy one chance and sixteen buy two. A hit
        // in this process immediately promotes either cold or warm code.
        const std::uint8_t age = reuse == A64::NativeReuse::Frequent ? 0 :
                                 reuse == A64::NativeReuse::Repeated ? 1 : 2;
        set.entries[slot] = Entry{std::move(block), age};
        return change;
    }

    bool empty() const { return occupied == 0; }
    size_t size() const { return occupied; }
    void clear() { sets.clear(); occupied = 0; }
private:
    struct Set {
        std::array<std::uint64_t, ways> tags{};
        unsigned used = 0, next = 0;
        std::array<Entry, ways> entries{};
    };
    Set& select(std::uint64_t location) {
        // Fold EL and FPCR into PC bits before selecting a set.
        const auto hash = (location ^ (location >> 32)) * UINT64_C(0x9e3779b97f4a7c15);
        return sets[(hash ^ (hash >> 32)) & (SetCount - 1)];
    }
    std::vector<Set> sets;
    size_t occupied = 0;
};

} // namespace Dynarmic::Backend::X64
