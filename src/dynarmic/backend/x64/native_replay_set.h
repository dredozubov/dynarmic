// SPDX-License-Identifier: 0BSD
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "dynarmic/interface/A64/physical_ir_cache.h"

namespace Dynarmic::Backend::X64 {

// Credits only byte-checked IR decodes that needed a new native emission.
// Generations come from the physical store. Collisions discard evidence, and
// the table survives native slab resets because it contains no code addresses.
template<size_t Slots = 131072, unsigned EpochShift = 16>
class ReemissionHistory {
    static_assert(std::has_single_bit(Slots));
    struct Sample {
        std::uint64_t generation = 0;
        std::uint32_t epoch = 0;
        std::uint8_t count = 0, prior_credit = 0;
        A64::NativeReuse published{};
    };
    std::vector<Sample> samples;
    std::uint64_t observations = 0;
    static A64::NativeReuse rank(unsigned count) {
        if (count >= 12) return A64::NativeReuse::Frequent;
        if (count >= 3) return A64::NativeReuse::Repeated;
        return A64::NativeReuse::Unknown;
    }
public:
    struct Result { A64::NativeReuse admission{}, publish{}; };
    Result observe(std::uint64_t generation, A64::NativeReuse prior) {
        if (!generation) return {prior, {}};
        if (samples.empty()) samples.resize(Slots);
        auto& sample = samples[generation & (Slots - 1)];
        const auto epoch = static_cast<std::uint32_t>(observations++ >> EpochShift);
        if (sample.generation != generation) {
            const std::uint8_t credit = prior == A64::NativeReuse::Frequent ? 11 :
                                        prior == A64::NativeReuse::Repeated ? 2 : 0;
            sample = {generation, epoch, 0, credit, prior};
        }
        const unsigned shift = std::min(5u, epoch - sample.epoch);
        sample.count >>= shift;
        sample.prior_credit >>= shift;
        sample.epoch = epoch;
        if (sample.count < 31) ++sample.count;
        Result result{rank(sample.count + sample.prior_credit), {}};
        const auto observed = rank(sample.count);
        if (observed > sample.published) result.publish = sample.published = observed;
        return result;
    }
};

// Four-way re-reference interval prediction. Tags only select candidates.
// The owner checks the execute mapping and bytes before promoting a hit.
template<class Block, size_t SetCount = 8192, size_t MaxSetCount = SetCount>
class NativeReplaySet {
    static_assert(std::has_single_bit(SetCount) && std::has_single_bit(MaxSetCount) && SetCount <= MaxSetCount);
    static constexpr unsigned ways = 4;
    static constexpr std::uint8_t oldest = 3;
public:
    struct Entry {
        Block block;
        std::uint8_t age{};
        void confirm() { age = 0; }
    };
    enum class Change { Insert, Replace, Evict, Bypass };

    Entry* find(std::uint64_t location) {
        if (sets.empty()) return nullptr;
        auto& set = select(location);
        for (unsigned i = 0; i < set.used; ++i)
            if (set.tags[i] == location) return &set.entries[i];
        return nullptr;
    }

    Change insert(std::uint64_t location, Block block, A64::NativeReuse reuse) {
        if (sets.empty()) sets.resize(set_count);
        auto& set = select(location);
        unsigned slot = 0;
        while (slot < set.used && set.tags[slot] != location) ++slot;
        Change change = Change::Replace;
        if (slot == set.used && set.used < ways) {
            ++set.used;
            ++occupied;
            change = Change::Insert;
        } else if (slot == ways) {
            if constexpr (SetCount < MaxSetCount) {
                if (set_count < MaxSetCount && growth_due(set, location, block.record_generation, reuse)) {
                    grow();
                    return insert(location, std::move(block), reuse);
                }
            }
            auto& entries = set.entries;
            const auto max_age = std::max_element(entries.begin(), entries.end(),
                [](const Entry& a, const Entry& b) { return a.age < b.age; })->age;
            // Protect a full set of recently used entries from a stream. Each
            // eight bypasses age the residents, so a new phase can enter.
            if (reuse == A64::NativeReuse::Unknown && max_age < 2) {
                if (++set.bypasses == 8) {
                    for (auto& entry : entries) ++entry.age;
                    set.bypasses = 0;
                }
                return Change::Bypass;
            }
            for (auto& entry : entries) entry.age += oldest - max_age;
            slot = set.next;
            while (entries[slot].age != oldest) slot = (slot + 1) % ways;
            set.next = (slot + 1) % ways;
            if constexpr (SetCount < MaxSetCount) {
                if (set_count < MaxSetCount) {
                    set.victim.location = set.tags[slot];
                    set.victim.generation = entries[slot].block.record_generation;
                }
            }
            change = Change::Evict;
        }
        set.tags[slot] = location;
        // First-use blocks compete for one probationary slot. Repeated
        // native emissions and live replay hits can protect a resident.
        const std::uint8_t age = reuse == A64::NativeReuse::Frequent ? 0 :
                                 reuse == A64::NativeReuse::Repeated ? 1 : 2;
        set.entries[slot] = Entry{std::move(block), age};
        return change;
    }

    bool empty() const { return occupied == 0; }
    size_t size() const { return occupied; }
    size_t capacity() const { return set_count * ways; }
    void clear() {
        // A slab rewind revokes every host code pointer and starts a new
        // pressure window. Only the learned numeric capacity survives.
        sets.clear();
        occupied = 0;
        contests = 0;
        contested_sets = 0;
        epoch = 1;
    }
private:
    struct Victim {
        std::uint64_t location = 0, generation = 0;
        std::uint64_t reported_epoch = 0;
    };
    struct Fixed {};
    struct Set {
        std::array<std::uint64_t, ways> tags{};
        unsigned used = 0, next = 0, bypasses = 0;
        std::array<Entry, ways> entries{};
        [[no_unique_address]] std::conditional_t<(SetCount < MaxSetCount), Victim, Fixed> victim;
    };
    Set& select(std::uint64_t location) {
        // The upper product bits distribute aligned PCs and their context tags.
        const auto hash = (location ^ (location >> 32)) * UINT64_C(0x9e3779b97f4a7c15);
        return sets[std::rotr(hash, 48) & (set_count - 1)];
    }
    bool growth_due(Set& set, std::uint64_t location, std::uint64_t generation, A64::NativeReuse reuse) {
        // A stream of new addresses, repeated contention in one set, and a
        // remap at the same VA cannot establish a larger working set.
        if (++contests > capacity()) {
            ++epoch;
            contests = 1;
            contested_sets = 0;
        }
        if (generation && reuse != A64::NativeReuse::Unknown &&
            set.victim.location == location && set.victim.generation == generation &&
            set.victim.reported_epoch != epoch) {
            set.victim.reported_epoch = epoch;
            ++contested_sets;
            return occupied >= set_count * 3 && contested_sets >= std::max<size_t>(2, set_count / 32);
        }
        return false;
    }

    void grow() {
        // Allocate before publishing the new mask or moving any live entries.
        static_assert(std::is_nothrow_move_assignable_v<Block>);
        std::vector<Set> old(set_count * 2);
        sets.swap(old);
        set_count = sets.size();
        for (auto& source : old) {
            // The extra index bit can only split an old set. Preserve each
            // resident's age and its order relative to the next victim.
            for (unsigned i = 0; i < source.used; ++i) {
                const unsigned slot = (source.next + i) % source.used;
                auto& destination = select(source.tags[slot]);
                const auto next = destination.used++;
                destination.tags[next] = source.tags[slot];
                destination.entries[next] = std::move(source.entries[slot]);
            }
        }
        epoch = 1;
        contests = 0;
        contested_sets = 0;
    }
    std::vector<Set> sets;
    size_t set_count = SetCount;
    size_t contests = 0, contested_sets = 0;
    std::uint64_t epoch = 1;
    size_t occupied = 0;
};

} // namespace Dynarmic::Backend::X64
