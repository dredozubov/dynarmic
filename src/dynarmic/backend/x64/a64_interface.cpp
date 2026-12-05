#include <sys/mman.h>
/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <atomic>
#include <cstdio>
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>

#include <unistd.h>

#include <boost/icl/interval_set.hpp>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/backend/x64/native_replay_set.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/physical_template.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::A64 {

// x86Sim Speed 31 (debug): X86SIM_A64_LIVE_BINS=<file>: live translations binned by guest PC (dyld cache, placed
// Mach-Os in the cache window's top, anything else = unplaced app / plug-in code), rewritten every 256 blocks.
static void LiveBin(u64 pc, size_t insns, size_t bytes) {
    static const char* path = getenv("X86SIM_A64_LIVE_BINS");
    if (!path) return;
    static std::atomic<u64> n[3][3];
    const int b = pc >= 0x180000000ull && pc < 0x2ac000000ull ? 0 : pc >= 0x2ac000000ull && pc < 0x300000000ull ? 1 : 2;  // tvOS / watchOS caches start at 0x180000000
    n[b][0]++; n[b][1] += insns; n[b][2] += bytes;
    if ((n[0][0] + n[1][0] + n[2][0]) % 256) return;
    char f[512];
    snprintf(f, sizeof f, "%s.%d", path, (int)getpid());
    if (FILE* o = fopen(f, "w")) {
        const char* nm[3] = {"cache", "placed", "other"};
        for (int i = 0; i < 3; i++)
            fprintf(o, "%s blocks %llu insns %llu x86 %llu\n", nm[i], (unsigned long long)n[i][0].load(), (unsigned long long)n[i][1].load(), (unsigned long long)n[i][2].load());
        fclose(o);
    }
}


using namespace Backend::X64;

static RunCodeCallbacks GenRunCodeCallbacks(A64::UserCallbacks* cb, CodePtr (*LookupBlock)(void* lookup_block_arg), void* arg, const A64::UserConfig& conf) {
    return RunCodeCallbacks{
        std::make_unique<ArgCallback>(LookupBlock, reinterpret_cast<u64>(arg)),
        std::make_unique<ArgCallback>(Devirtualize<&A64::UserCallbacks::AddTicks>(cb)),
        std::make_unique<ArgCallback>(Devirtualize<&A64::UserCallbacks::GetTicksRemaining>(cb)),
        conf.enable_cycle_counting,
        [conf](BlockOfCode& code) {  // x86Sim Perf 14: pinned guest registers back to the JitState
            for (size_t i = 0; i < 4; i++) {
                if (const int g = conf.pinned_regs[i]; g >= 0) {
                    const Xbyak::Reg64 h = i == 0 ? code.r12 : i == 1 ? code.r13 : i == 2 ? code.r14 : code.rbp;
                    if (g == 32) {
                        code.mov(code.dword[code.r15 + JSO(cpsr_nzcv)], h.cvt32());
                    } else {
                        code.mov(code.qword[code.r15 + (g == 31 ? JSO(sp) : JSO(reg) + 8 * g)], h);
                    }
                }
            }
        },
    };
}

static std::function<void(BlockOfCode&)> GenRCP(const A64::UserConfig& conf) {
    return [conf](BlockOfCode& code) {
        if (conf.page_table) {
            code.mov(code.r14, mcl::bit_cast<u64>(conf.page_table));
        }
        if (conf.fastmem_pointer) {
            code.mov(code.r13, *conf.fastmem_pointer);
        }
        for (size_t i = 0; i < 4; i++) {  // x86Sim Perf 14: pinned guest registers from the JitState
            if (const int g = conf.pinned_regs[i]; g >= 0) {
                const Xbyak::Reg64 h = i == 0 ? code.r12 : i == 1 ? code.r13 : i == 2 ? code.r14 : code.rbp;
                if (g == 32) {
                    code.mov(h.cvt32(), code.dword[code.r15 + JSO(cpsr_nzcv)]);
                } else {
                    code.mov(h, code.qword[code.r15 + (g == 31 ? JSO(sp) : JSO(reg) + 8 * g)]);
                }
            }
        }
    };
}

static Optimization::PolyfillOptions GenPolyfillOptions(const BlockOfCode& code) {
    return Optimization::PolyfillOptions{
        .sha256 = !code.HasHostFeature(HostFeature::SHA),
        .vector_multiply_widen = true,
    };
}

// x86Sim: the translation side of a Jit (code, block map, emitter, fast dispatch table). A plain Jit owns one; with
// UserConfig::shared_translations several Jits (threads) share one. The dispatcher's block lookup finds the running
// Jit through a thread_local (t_running), so the emitted code does not depend on which Jit runs it.
struct Jit::SharedCode final {
    explicit SharedCode(UserConfig conf_)
            : conf(conf_)
            , block_of_code(GenRunCodeCallbacks(conf.callbacks, &LookupBlockThunk, nullptr, conf), JitStateInfo{A64JitState{}, static_cast<size_t>(A64JitState::kR15Bias)}, conf.code_cache_size, GenRCP(conf))
            , emitter(block_of_code, conf, nullptr)
            , polyfill_options(GenPolyfillOptions(block_of_code)) {
        emitter.shared_invalidate_gen = &invalidate_gen;
    }

    static CodePtr LookupBlockThunk(void*);

    const UserConfig conf;
    BlockOfCode block_of_code;
    A64EmitX64 emitter;
    Optimization::PolyfillOptions polyfill_options;
    std::recursive_mutex& mutex() { return emitter.shared_mutex; }
    Jit::SharedStats stats;  // under mutex()
    // Bumped under mutex() on every shared Invalidate/Clear so a thread that translated IR
    // without the lock can detect a concurrent invalidation and discard that IR.
    u64 invalidate_gen = 0;
};

Jit::SharedStats Jit::GetSharedStats(const SharedCode& shared) {
    return shared.stats;
}

void Jit::WithSharedLock(SharedCode& shared, void (*fn)(void*), void* arg) {
    std::unique_lock lock{shared.mutex()};
    fn(arg);
}

std::vector<std::uint64_t> Jit::GetDynamicDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi) {
    return shared.emitter.DynamicDescriptors(lo, hi);
}

std::vector<std::uint64_t> Jit::GetUsedImageDescriptors(SharedCode& shared, std::uint64_t lo, std::uint64_t hi) {
    return shared.emitter.UsedImageDescriptors(lo, hi);
}

void Jit::SetCodeCacheAddress(std::uint64_t address) {
    Backend::X64::SetNextCodeCacheAddress(address);
}

void Jit::SetHostCallStubs(void* base, std::size_t bytes) {
    Backend::X64::SetHostCallStubs(base, bytes);
}

void Jit::SetFastDispatchEntries(std::size_t n) {
    Backend::X64::SetFastDispatchEntries(n);
}

void Jit::LockShared(SharedCode& shared) {
    shared.mutex().lock();
}

void Jit::UnlockShared(SharedCode& shared) {
    shared.mutex().unlock();
}

std::string Jit::GetMemoryReport(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return shared.emitter.MemoryReport();
}

std::shared_ptr<Jit::SharedCode> Jit::MakeSharedCode(UserConfig conf) {
    ASSERT(conf.shared_translations);
    return std::make_shared<SharedCode>(conf);
}

std::size_t Jit::SavePersistentCache(SharedCode& shared, const std::string& path,
                                     const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                     std::uint64_t cache_lo, std::uint64_t cache_hi) {
    if (shared.conf.pauth || shared.conf.system) return 0; // The persistent format does not identify the PA profile.
    return shared.emitter.SavePersistentCache(path, cache_uuid, build_id, cache_lo, cache_hi);  // locks itself
}

std::size_t Jit::LoadPersistentCache(SharedCode& shared, const std::string& path,
                                     const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                                     std::uint64_t cache_lo, std::uint64_t cache_hi, bool shared_image) {
    std::unique_lock lock{shared.mutex()};
    if (shared.conf.pauth || shared.conf.system) return 0;
    const size_t n = shared.emitter.LoadPersistentCache(path, cache_uuid, build_id, cache_lo, cache_hi, shared_image);
    if (n) {
        shared.stats.blocks += n;
    }
    return n;
}

struct Jit::Impl final {
public:
    Impl(Jit*, UserConfig thread_conf, std::shared_ptr<SharedCode> shared_)
            : shared(shared_ ? std::move(shared_) : std::make_shared<SharedCode>(thread_conf))
            , conf(shared->conf)
            , block_of_code(shared->block_of_code)
            , emitter(shared->emitter)
            , polyfill_options(shared->polyfill_options) {
        ASSERT(conf.page_table_address_space_bits >= 12 && conf.page_table_address_space_bits <= 64);
        jit_state.pauth = thread_conf.pauth;
        jit_state.system = thread_conf.system;
        ASSERT((thread_conf.system != nullptr) == (conf.system != nullptr));
        if (jit_state.system) {
            ASSERT(!conf.shared_translations && conf.check_halt_on_memory_access);
            jit_state.sp = jit_state.system->sp_el0;
            jit_state.SetPstate(0x3c5);  // Masked EL1h.
        }
        ASSERT((thread_conf.pauth != nullptr) == (conf.pauth != nullptr));
        ASSERT(!conf.pauth || block_of_code.HasHostFeature(HostFeature::AES));
        jit_state.tpidr_el0_ptr = thread_conf.tpidr_el0;
        jit_state.tpidrro_el0_ptr = thread_conf.tpidrro_el0;
        if (conf.global_monitor) {
            jit_state.excl_address_ptr = GetExclusiveMonitorAddressPointer(conf.global_monitor, thread_conf.processor_id);
            jit_state.excl_value_ptr = GetExclusiveMonitorValuePointer(conf.global_monitor, thread_conf.processor_id);
            jit_state.excl_lock_ptr =
                reinterpret_cast<void*>(const_cast<int*>(GetExclusiveMonitorLockPointer(conf.global_monitor)));
            jit_state.excl_addresses_base = GetExclusiveMonitorAddressPointer(conf.global_monitor, 0);
            if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::Unsafe_IgnoreGlobalMonitor)) {
                jit_state.excl_address_ptr = &jit_state.own_excl_address;
                jit_state.excl_value_ptr = jit_state.own_excl_value;
            }
        }
    }

    ~Impl() {
        if (profile_replay) ReportReplayProfile();
        if (profile.trained_admissions) {
            std::fprintf(stderr, "a64engine-trained cpu=%zu admissions=%" PRIu64 " replays=%" PRIu64 "\n",
                         conf.processor_id, profile.trained_admissions, profile.trained_replays);
        }
        if (native_replays) conf.physical_ir_cache->NativeReplays(native_replays);
    }

    void Pretranslate(u64 location_descriptor) {
        // System fetch callbacks use the current EL, including for pretranslation.
        if (conf.system) {
            location_descriptor = (location_descriptor & ~A64::LocationDescriptor::el1_mask) | jit_state.SystemLocationKey();
        }
        GetBlock(IR::LocationDescriptor{location_descriptor});
    }
    bool PretranslateCollect(u64 location_descriptor, std::vector<u64>& successors) {
        const u64 before = shared ? shared->stats.blocks : 0;
        emitter.aot_successors = &successors;
        Pretranslate(location_descriptor);
        emitter.aot_successors = nullptr;
        return !shared || shared->stats.blocks != before;
    }

    HaltReason DeliverAbort(HaltReason hr) {
        auto* sys = jit_state.system;
        if (sys && Has(hr, HaltReason::PointerAuthenticationFault) && jit_state.pauth) {
            jit_state.TakeSynchronousException(jit_state.pc, static_cast<u32>(jit_state.pauth->esr_el1));
            return hr & ~HaltReason::PointerAuthenticationFault;
        }
        if (sys && Has(hr, HaltReason::MemoryAbort) && sys->data_abort) {
            const auto fault = *sys->data_abort;
            sys->data_abort.reset();
            sys->far_el1 = fault.address;
            jit_state.TakeSynchronousException(jit_state.pc, fault.syndrome);
            return hr & ~HaltReason::MemoryAbort;
        }
        return hr;
    }

    HaltReason Run() {
        // x86sim: Run may be re-entered from a callback (a native function calling back into guest code on the same
        // thread). The caller saves and restores the guest state around the nested run. Code may only be freed at the
        // outermost level: the outer run is still inside a block. A nested run passes cache invalidation requests on.
        const bool nested = run_depth > 0;
        if (!nested) {
            PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));
        }
        // Shared IC invalidate unlinks blocks but does not touch per-thread RSB. Drop stale return
        // predictions whenever we observe a newer invalidate_gen (monotonic, lock-free read).
        if (conf.shared_translations && shared) {
            const u64 gen = shared->invalidate_gen;
            if (gen != rsb_invalidate_gen) {
                rsb_invalidate_gen = gen;
                jit_state.ResetRSB();
            }
            jit_state.invalidate_gen_ptr = &shared->invalidate_gen;
            jit_state.rsb_gen = rsb_invalidate_gen;
        }

        is_executing = true;
        ++run_depth;
        Impl* const outer_running = t_running;
        t_running = this;
        SCOPE_EXIT {
            t_running = outer_running;
            if (--this->run_depth == 0) {
                this->is_executing = false;
            }
        };

        // TODO: Check code alignment

        const CodePtr current_code_ptr = [this] {
            // RSB optimization
            const u32 new_rsb_ptr = (jit_state.rsb_ptr - 1) & A64JitState::RSBPtrMask;
            if (jit_state.GetUniqueHash() == jit_state.rsb_location_descriptors[new_rsb_ptr]) {
                jit_state.rsb_ptr = new_rsb_ptr;
                return reinterpret_cast<CodePtr>(jit_state.rsb_codeptrs[new_rsb_ptr]);
            }

            return GetCurrentBlock();
        }();

        const HaltReason hr = block_of_code.RunCode(&jit_state, current_code_ptr);

        if (!nested) {
            PerformRequestedCacheInvalidation(hr, true);
        } else if (Has(hr, HaltReason::CacheInvalidation)) {
            Atomic::Or(&jit_state.halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
        }

        return DeliverAbort(hr);
    }

    HaltReason Step() {
        ASSERT(!is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));

        is_executing = true;
        Impl* const outer_running = t_running;
        t_running = this;
        SCOPE_EXIT {
            t_running = outer_running;
            this->is_executing = false;
        };

        const HaltReason hr = block_of_code.StepCode(&jit_state, GetCurrentSingleStep());

        PerformRequestedCacheInvalidation(hr, true);

        return DeliverAbort(hr);
    }

    bool InvalidateSystemTranslations(bool lower_va = false, std::optional<u64> page = {}) {
        ASSERT(jit_state.system && !is_executing);
        auto& sys = *jit_state.system;
        // Without an operand the receiver needs a 48-bit TTBR0 window to
        // cover all possible issuers. A single page can be checked directly.
        const unsigned t0sz = sys.tcr_el1 & 63;
        const bool fits = t0sz >= 16 && t0sz <= 48 &&
                          (page ? (*page & 4095) == 0 && *page < (u64{1} << (64 - t0sz)) : t0sz == 16);
        const bool retain_upper = lower_va && fits && conf.system_split_ttbr &&
                                  (sys.sctlr_el1 & 1) && ((sys.tcr_el1 >> 14) & 3) == 0;
        // The issuer's lower-VA conditions hold here too: retire only the page.
        const bool precise_tlb = retain_upper && page && ((sys.tcr_el1 >> 59) & 1) == 0 &&
                                 conf.invalidate_lower_tlb_page &&
                                 conf.invalidate_lower_tlb_page(conf.callbacks, *page);
        if (!precise_tlb) ++sys.translation_generation;
        const bool precise = retain_upper && conf.system_precise_lower_tlbi && !sys.lower_fetch_may_span_pages;
        jit_state.InvalidateSystemCode(retain_upper, precise ? page : std::nullopt);
        using Flush = A64JitState::CodeFlush;
        const auto retired = PerformRequestedCacheInvalidation(HaltReason::CacheInvalidation);
        if (retired == Flush::Lower || retired == Flush::All) {
            // Broad retirement expires every fetch fill, including unproven
            // ones a precise TLB retire kept, before the flag can reset.
            if (precise_tlb) {
                ++sys.translation_generation;
                if (sys.tlb) sys.tlb->Select(sys.translation_generation, jit_state.pstate_control);
            }
            // No fetch could intervene between that change and retirement.
            if (conf.system_precise_lower_tlbi) sys.lower_fetch_may_span_pages = false;
        }
        return page ? retired == Flush::Page : retired == Flush::Lower;
    }

    bool InvalidateSystemTranslationsForUpperPage(u64 va) {
        ASSERT(jit_state.system && !is_executing);
        auto& sys = *jit_state.system;
        const unsigned t1sz = (sys.tcr_el1 >> 16) & 63;
        constexpr u64 page_mask = (u64{1} << 44) - 1;
        const bool compatible =
            (va & 4095) == 0 && (va >> 56) == 0xff && ((va >> 55) & 1) == 1 &&
            conf.system_split_ttbr && (sys.sctlr_el1 & 1) &&
            ((sys.tcr_el1 >> 59) & 1) == 0 && ((sys.tcr_el1 >> 30) & 3) == 2 &&
            t1sz >= 16 && t1sz <= 48 &&
            (((~(va >> 12)) & page_mask) < (u64{1} << (64 - t1sz - 12)));
        if (compatible &&
            jit_state.system_flush_pending == A64JitState::CodeFlush::None &&
            !invalidate_entire_cache && invalid_cache_ranges.empty() &&
            conf.upper_exec_covers_page && !conf.upper_exec_covers_page(conf.callbacks, va)) {
            if (conf.invalidate_upper_tlb_page && conf.invalidate_upper_tlb_page(conf.callbacks, va)) {
                return true;
            }
            ++sys.translation_generation;
            if (sys.tlb) sys.tlb->Select(sys.translation_generation, jit_state.pstate_control);
            return true;
        }
        InvalidateSystemTranslations();
        return false;
    }

    void ClearCache() {
        if (conf.shared_translations) {
            // Must use emitter.ClearCache() (O(map size) clear of descriptors/FD/block_ranges), not a
            // full-range InvalidateCacheRanges. Invalidate leaves block_ranges populated (dynarmic TODO)
            // and walks every block under the shared mutex — after minutes of SpringBoard that stalls
            // every thread for seconds and surfaces as BKS/XPC assert failures.
            std::unique_lock lock{shared->mutex()};
            ++shared->invalidate_gen;
            emitter.ClearCache();
            return;
        }
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(u64 start_address, size_t length) {
        const auto end_address = static_cast<u64>(start_address + length - 1);
        const auto range = boost::icl::discrete_interval<u64>::closed(start_address, end_address);
        if (conf.shared_translations) {
            std::unique_lock lock{shared->mutex()};
            // x86sim: bump the generation (every thread drops its whole RSB on its next return) only when a block was
            // actually unlinked. JavaScriptCore calls sys_icache_invalidate for every code write and patch (thousands
            // per page load), mostly on freshly written code that was never translated: no RSB entry can point there.
            // Bumped after the unlink, still under the lock, so a thread seeing the new gen also sees the unlinked blocks.
            if (emitter.InvalidateCacheRanges(boost::icl::interval_set<u64>{range})) {
                ++shared->invalidate_gen;
            }
            return;
        }
        std::unique_lock lock{invalidation_mutex};
        invalid_cache_ranges.add(range);
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        ASSERT(!is_executing);
        A64JitState fresh{};
        fresh.pauth = jit_state.pauth;
        fresh.system = jit_state.system;
        if (fresh.system) {
            fresh.system->data_abort.reset();
            fresh.sp = fresh.system->sp_el0;
            ++fresh.system->translation_generation;
            fresh.SetPstate(0x3c5);
            fresh.InvalidateSystemCode();
        }
        fresh.tpidr_el0_ptr = jit_state.tpidr_el0_ptr;
        fresh.tpidrro_el0_ptr = jit_state.tpidrro_el0_ptr;
        fresh.excl_address_ptr = jit_state.excl_address_ptr;
        fresh.excl_value_ptr = jit_state.excl_value_ptr;
        fresh.excl_lock_ptr = jit_state.excl_lock_ptr;
        fresh.excl_addresses_base = jit_state.excl_addresses_base;
        jit_state = fresh;  // own_excl_* live in jit_state itself, so excl_*_ptr stay valid
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&jit_state.halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&jit_state.halt_reason, ~static_cast<u32>(hr));
    }

    u64 GetSP() const {
        return jit_state.sp;
    }

    void SetSP(u64 value) {
        jit_state.sp = value;
    }

    u64 GetPC() const {
        return jit_state.pc;
    }

    void SetPC(u64 value) {
        jit_state.pc = value;
    }

    std::optional<u64> GuestBlockAtHostAddress(u64 rip) {
        std::unique_lock lock{emitter.shared_mutex, std::defer_lock};
        if (conf.shared_translations) {
            lock.lock();
        }
        const std::optional<u64> loc = emitter.BlockContaining(rip);
        if (!loc) {
            return std::nullopt;
        }
        return A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.PC();
    }

    void LoadPinnedFromHost(const u64 host[4]) {
        for (size_t i = 0; i < 4; i++) {
            const int g = conf.pinned_regs[i];
            if (g == 32) {
                jit_state.cpsr_nzcv = static_cast<u32>(host[i]);
            } else if (g == 31) {
                jit_state.sp = host[i];
            } else if (g >= 0) {
                jit_state.reg[g] = host[i];
            }
        }
    }

    void StorePinnedToHost(u64 host[4]) const {
        for (size_t i = 0; i < 4; i++) {
            const int g = conf.pinned_regs[i];
            if (g == 32) {
                host[i] = (host[i] & ~u64(0xFFFFFFFF)) | jit_state.cpsr_nzcv;
            } else if (g == 31) {
                host[i] = jit_state.sp;
            } else if (g >= 0) {
                host[i] = jit_state.reg[g];
            }
        }
    }

    const void* ForceReturnAddress() const {
        return block_of_code.GetForceReturnFromRunCodeAddress();
    }

    Jit::StatePointers GetStatePointers() {
        return {jit_state.reg.data(), &jit_state.sp, &jit_state.pc, jit_state.vec.data()};
    }

    u64 GetRegister(size_t index) const {
        if (index == 31)
            return GetSP();
        return jit_state.reg.at(index);
    }

    void SetRegister(size_t index, u64 value) {
        if (index == 31)
            return SetSP(value);
        jit_state.reg.at(index) = value;
    }

    std::array<u64, 31> GetRegisters() const {
        return jit_state.reg;
    }

    void SetRegisters(const std::array<u64, 31>& value) {
        jit_state.reg = value;
    }

    Vector GetVector(size_t index) const {
        return {jit_state.vec.at(index * 2), jit_state.vec.at(index * 2 + 1)};
    }

    void SetVector(size_t index, Vector value) {
        jit_state.vec.at(index * 2) = value[0];
        jit_state.vec.at(index * 2 + 1) = value[1];
    }

    std::array<Vector, 32> GetVectors() const {
        std::array<Vector, 32> ret;
        static_assert(sizeof(ret) == sizeof(jit_state.vec));
        std::memcpy(ret.data(), jit_state.vec.data(), sizeof(jit_state.vec));
        return ret;
    }

    void SetVectors(const std::array<Vector, 32>& value) {
        static_assert(sizeof(value) == sizeof(jit_state.vec));
        std::memcpy(jit_state.vec.data(), value.data(), sizeof(jit_state.vec));
    }

    u32 GetFpcr() const {
        return jit_state.GetFpcr();
    }

    void SetFpcr(u32 value) {
        jit_state.SetFpcr(value);
    }

    u32 GetFpsr() const {
        return jit_state.GetFpsr();
    }

    void SetFpsr(u32 value) {
        jit_state.SetFpsr(value);
    }

    u32 GetPstate() const {
        return jit_state.GetPstate();
    }

    void SetPstate(u32 value) {
        jit_state.SetPstate(value);
    }

    void ClearExclusiveState() {
        jit_state.exclusive_state = 0;
    }

    bool IsExecuting() const {
        return is_executing;
    }

    void DumpDisassembly() const {
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        Common::DumpDisassembledX64(block_of_code.GetCodeBegin(), size);
    }

    std::vector<std::string> Disassemble() const {
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        return Common::DisassembleX64(block_of_code.GetCodeBegin(), size);
    }

    // Perf 1: initial-exec (no __tls_get_addr per LookupBlockThunk; 8 bytes of glibc's static TLS surplus)
    static thread_local Impl* t_running __attribute__((tls_model("initial-exec")));
    CodePtr GetCurrentBlock() {
        return GetBlock(GetCurrentLocation());
    }

private:

    IR::LocationDescriptor GetCurrentLocation() const {
        return IR::LocationDescriptor{jit_state.GetUniqueHash()};
    }

    CodePtr GetCurrentSingleStep() {
        return GetBlock(A64::LocationDescriptor{GetCurrentLocation()}.SetSingleStepping(true));
    }

    struct NativeBlock {
        PhysicalIRKey key{};
        std::vector<u8> instructions;
        A64EmitX64::BlockDescriptor block{};
        NativeReuse reuse = NativeReuse::Unknown;
        u64 record_generation = 0;
        bool trained = false;
    };
    using ReplaySet = NativeReplaySet<NativeBlock, 8192, 32768>;

    struct ReplayProfile {
        u64 misses = 0;
        u64 admissions = 0, replacements = 0, evictions = 0;
        u64 trained_admissions = 0, trained_replays = 0;
        u64 bypasses = 0, reemission_promotions = 0;
        u64 failed_fetches = 0, changed_keys = 0, changed_bytes = 0;
        u64 soft_flushes = 0, hard_flushes = 0;
        u64 lower_flushes = 0, page_flushes = 0;
        u64 miss_ns = 0, replay_ns = 0, fetch_ns = 0, restore_ns = 0;
        size_t peak = 0;
    };

    static u64 MonoNs() {
        timespec t{};
        clock_gettime(CLOCK_MONOTONIC, &t);
        return u64(t.tv_sec) * u64{1000000000} + u64(t.tv_nsec);
    }
    struct MissTimer {
        u64* acc;
        u64 start;
        explicit MissTimer(u64* a) : acc(a), start(a ? MonoNs() : 0) {}
        ~MissTimer() { if (acc) *acc += MonoNs() - start; }
    };

    void ReportReplayProfile() const {
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        std::fprintf(stderr,
                     "a64engine-replay cpu=%zu mono_ns=%" PRIu64 " live_misses=%" PRIu64
                     " replays=%" PRIu64 " admissions=%" PRIu64 " replacements=%" PRIu64
                     " evictions=%" PRIu64 " trained_admissions=%" PRIu64 " trained_replays=%" PRIu64
                     " bypasses=%" PRIu64 " reemission_promotions=%" PRIu64
                     " failed_fetches=%" PRIu64 " changed_keys=%" PRIu64
                     " changed_bytes=%" PRIu64 " soft_flushes=%" PRIu64 " hard_flushes=%" PRIu64
                     " lower_flushes=%" PRIu64 " page_flushes=%" PRIu64 " ttbr0_writes=%" PRIu64
                     " ttbr0_code_flushes=%" PRIu64 " miss_ns=%" PRIu64 " replay_ns=%" PRIu64
                     " fetch_ns=%" PRIu64 " restore_ns=%" PRIu64 " entries=%zu peak=%zu capacity=%zu\n",
                     conf.processor_id, u64(now.tv_sec) * u64{1000000000} + u64(now.tv_nsec),
                     profile.misses, native_replays, profile.admissions, profile.replacements,
                     profile.evictions, profile.trained_admissions, profile.trained_replays,
                     profile.bypasses, profile.reemission_promotions, profile.failed_fetches, profile.changed_keys,
                     profile.changed_bytes, profile.soft_flushes, profile.hard_flushes, profile.lower_flushes,
                     profile.page_flushes, jit_state.ttbr0_writes, jit_state.ttbr0_code_flushes, profile.miss_ns,
                     profile.replay_ns, profile.fetch_ns, profile.restore_ns, native_blocks.size(), profile.peak,
                     native_blocks.capacity());
    }

    CodePtr TryNativeBlock(IR::LocationDescriptor location) {
        auto* slot = native_blocks.find(location.Value());
        if (!slot) return nullptr;
        auto& entry = slot->block;
        const auto desc = A64::LocationDescriptor(location);
        PhysicalIRKey key{0, desc.SetPC(0).UniqueHash(), 0, 0};
        std::array<u8, max_native_bytes> bytes;
        const u64 fetch_start = profile_replay ? MonoNs() : 0;
        const bool fetched = conf.physical_ir_fetch(conf.callbacks, desc.PC(), key, bytes.data(), entry.instructions.size());
        const u64 fetch_end = profile_replay ? MonoNs() : 0;
        if (profile_replay) profile.fetch_ns += fetch_end - fetch_start;
        if (!fetched) {
            if (profile_replay) ++profile.failed_fetches;
            return nullptr;
        }
        if (key != entry.key) {
            if (profile_replay) ++profile.changed_keys;
            return nullptr;
        }
        if (!std::equal(entry.instructions.begin(), entry.instructions.end(), bytes.begin())) {
            if (profile_replay) ++profile.changed_bytes;
            return nullptr;
        }
        emitter.RestoreSystemBlock(location, entry.block, entry.instructions.size());
        if (profile_replay) profile.restore_ns += MonoNs() - fetch_end;
        slot->confirm();
        if (entry.trained) ++profile.trained_replays;
        ++native_replays;
        return entry.block.entrypoint;
    }

    IR::Block TranslateBlock(IR::LocationDescriptor location, A64::MemoryReadCodeFuncType get_code,
                             A64::TranslationOptions topts, NativeBlock& native) {
        const A64::LocationDescriptor descriptor{location};
        A64::PhysicalIRKey key{0, descriptor.SetPC(0).UniqueHash(), 0, 0};
        std::array<u8, 4096> page;
        // These two options can read outside the frontend's block extent.
        const size_t remaining = 4096 - (descriptor.PC() & 4095);
        const size_t prefix = std::min<size_t>(128, remaining);
        const auto fetch = [&](size_t size) {
            return conf.physical_ir_fetch(conf.callbacks, descriptor.PC(), key, page.data(), size);
        };
        bool eligible = conf.system && conf.physical_ir_cache && conf.physical_ir_fetch &&
                        !conf.link_import_stubs && !conf.fuse_svc_ret && fetch(prefix);
        const bool precise_exits = conf.system && conf.check_halt_on_memory_access;
        const u64 options = (u64(conf.optimizations) << 32) | u64(conf.dczid_el0 & 15) |
                            (u64(polyfill_options.sha256) << 4) | (u64(polyfill_options.vector_multiply_widen) << 5) |
                            (u64(topts.define_unpredictable_behaviour) << 6) | (u64(topts.hook_hint_instructions) << 7) |
                            (u64(topts.pauth) << 8) | (u64(topts.native_casp128) << 9) |
                            (u64(topts.wall_clock_cntpct) << 10) | (u64(conf.check_halt_on_memory_access) << 11) |
                            (u64(conf.hook_data_cache_operations) << 12) | (u64(topts.system_pair64) << 13) |
                            (u64(precise_exits) << 14);
        size_t captured = prefix;
        const auto save_native_source = [&](size_t bytes, NativeReuse reuse, bool trained) {
            // Keep only instruction spans proven by the physical IR format.
            // Fastmem can recompile a block with a different fault strategy.
            if (bytes > max_native_bytes || conf.fastmem_pointer || emitter.aot_successors) return;
            native.key = key;
            native.reuse = reuse;
            native.trained = trained;
            native.instructions.assign(page.begin(), page.begin() + bytes);
        };
        const auto read_snapshot = [&](u64 va) -> std::optional<u32> {
            const auto distance = va - descriptor.PC();
            if ((va & 3) || distance > captured - 4) return {};
            u32 instruction;
            std::memcpy(&instruction, page.data() + distance, sizeof(instruction));
            return instruction;
        };
        std::optional<IR::Block> short_block;
        if (eligible) {
            const auto original = key;
            NativeReuse reuse = NativeReuse::Unknown;
            u64 generation = 0;
            const auto lookup = [&] { return conf.physical_ir_cache->LookupForEmission(key, physical_record, reuse, generation); };
            auto source = lookup();
            size_t source_bytes = 0;
            const auto decode = [&]() -> std::optional<IR::Block> {
                if (source == A64::IRCacheSource::Miss) return {};
                auto block = IR::DecodePhysicalTemplate(location, std::span(page).first(captured),
                                                        physical_record, options, physical_references, source_bytes);
                if (block) {
                    conf.physical_ir_cache->Hit(source);
                    save_native_source(source_bytes, reuse, source == IRCacheSource::Disk && reuse != NativeReuse::Unknown);
                    native.record_generation = generation;
                }
                return block;
            };
            if (auto cached = decode()) return std::move(*cached);
            if (prefix < remaining) {
                // A cold short block needs only the first permission walk. Do
                // not synthesize a fault or emit a partial block at the prefix.
                if (source_bytes <= prefix) {
                    auto bounded_options = topts;
                    bounded_options.memory_read_code = read_snapshot;
                    short_block = A64::TranslatePrefix(descriptor, read_snapshot, std::move(bounded_options), prefix / 4);
                }
                if (!short_block) {
                    captured = remaining;
                    eligible = fetch(captured);
                    if (eligible) {
                        if (key != original) source = lookup();
                        if (auto cached = decode()) return std::move(*cached);
                    }
                }
            }
        }
        if (eligible && !short_block) {
            get_code = read_snapshot;
            topts.memory_read_code = get_code;
        }
        IR::Block ir_block = short_block ? std::move(*short_block) : A64::Translate(descriptor, get_code, topts);
        // A64MergeInterpretBlocksPass may fetch more code through callbacks.
        // Interpret terminals do not qualify for the physical template format.
        Optimization::PolyfillPass(ir_block, polyfill_options);
        Optimization::A64CallbackConfigPass(ir_block, conf);
        Optimization::NamingPass(ir_block);
        if (conf.HasOptimization(OptimizationFlag::GetSetElimination) && (precise_exits || !conf.check_halt_on_memory_access)) {
            Optimization::A64GetSetElimination(ir_block, precise_exits);
            Optimization::DeadCodeElimination(ir_block, precise_exits);
        }
        if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::ConstantPropagation(ir_block);
            Optimization::DeadCodeElimination(ir_block, precise_exits);
        }
        if (conf.HasOptimization(OptimizationFlag::MiscIROpt)) {
            Optimization::A64MergeInterpretBlocksPass(ir_block, conf.callbacks);
        }
        if (conf.link_import_stubs && conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::A64StubLinkPass(ir_block, conf.callbacks);
        }
        Optimization::IdentityRemovalPass(ir_block);
        Optimization::VerificationPass(ir_block);
        if (eligible) {
            const auto bytes = A64::LocationDescriptor(ir_block.EndLocation()).PC() - descriptor.PC();
            if (bytes && bytes <= captured) {
                auto record = IR::EncodePhysicalTemplate(ir_block, std::span(page).first(bytes), options);
                if (!record.empty()) {
                    conf.physical_ir_cache->Store(key, record);
                    save_native_source(bytes, NativeReuse::Unknown, false);
                }
            }
        }
        return ir_block;
    }

    CodePtr GetBlock(IR::LocationDescriptor current_location) {
        // Shared mode: hold the mutex only for map lookup and Emit. IR Translate/opts run unlocked so
        // other threads can still LookupBlock/Emit. A concurrent Invalidate bumps invalidate_gen; if it
        // changed while we translated, discard the IR and retry (the map may already have a fresh block).
        std::unique_lock lock{shared->mutex(), std::defer_lock};
        // x86Sim Speed 8: FastDispatch first (re-entry from the run loop after native calls: ~15% of Preferences went
        // to the lf_map path), then the lock-free map, then the locked path. Entries are only ever written with the
        // shared mutex held, which every invalidation also holds: a thread that invalidated code it just wrote can
        // never find the old block here afterwards (Speed 7's lock-free fill could put one back: iconservicesagent and
        // Preferences crashes). After a lock-free hit the entry is filled only if the mutex is free (try_lock), from
        // a lookup under it.
        const bool fd = conf.shared_translations && fd_fill;
        const bool count = PerfCounters() && shared;
        if (count) {
            Count(shared->stats.getblock);
        }
        // Perf 1: per-thread L0 first (see L0Entry)
        L0Entry* l0e = nullptr;
        if (fd && l0_on && !fd_verify) {
            const u64 gen = shared->invalidate_gen;
            if (gen != l0_gen) {
                l0.fill(L0Entry{~0ull, nullptr});
                l0_gen = gen;
            }
            l0e = &L0Slot(current_location.Value());
            if (l0e->desc == current_location.Value()) {
                if (count) {
                    Count(shared->stats.l0_hits);
                }
                return l0e->ep;
            }
        }
        if (fd) {
            if (const CodePtr ep = emitter.FastDispatchProbe(current_location.Value())) {
                if (!fd_verify) {
                    if (count) {
                        Count(shared->stats.probe_hits);
                    }
                    if (l0e) {
                        *l0e = L0Entry{current_location.Value(), ep};
                    }
                    return ep;
                }
                // X86SIM_A64_GETBLOCK_FD_VERIFY=1 (debug): check every probe hit against the map under the mutex.
                lock.lock();
                const auto block = emitter.GetBasicBlock(current_location);
                const CodePtr want = block ? block->entrypoint : nullptr;
                if (want != ep) {
                    std::fprintf(stderr, "a64 getblock-fd: MISMATCH desc %#llx probe %p (owner %#llx) map %p (owner %#llx) gen %llu\n",
                                 (unsigned long long)current_location.Value(), (const void*)ep, (unsigned long long)emitter.OwnerOf(ep),
                                 (const void*)want, (unsigned long long)(want ? emitter.OwnerOf(want) : 0),
                                 (unsigned long long)shared->invalidate_gen);
                    const u32 end = fill_ring_pos.load();
                    int shown = 0;
                    for (u32 k = 0; k < kFillRing && shown < 4; k++) {
                        const FillRec& f = fill_ring[(end - 1 - k) % kFillRing];
                        if (f.desc == current_location.Value() || f.code == ep) {
                            std::fprintf(stderr, "a64 getblock-fd:   fill#%u desc %#llx code %p path %u gen %u tid %d\n", end - 1 - k,
                                         (unsigned long long)f.desc, f.code, f.path, f.gen, f.tid);
                            shown++;
                        }
                    }
                }
                if (want) {
                    return want;
                }
                lock.unlock();
            }
        }
        if (conf.shared_translations) {
            if (const CodePtr ep = emitter.LookupEntrypoint(current_location)) {
                if (fd && lock.try_lock()) {
                    if (const CodePtr now = emitter.LookupEntrypoint(current_location)) {
                        emitter.FastDispatchFill(current_location.Value(), now);
                        RecordFill(current_location.Value(), now, 1);
                    }
                }
                if (count) {
                    Count(shared->stats.lf_hits);
                }
                if (l0e) {
                    *l0e = L0Entry{current_location.Value(), ep};
                }
                return ep;
            }
        }
        for (;;) {
            if (conf.shared_translations) {
                lock.lock();
            }
            shared->stats.lookups++;
            if (auto block = emitter.GetBasicBlock(current_location)) {
                if (fd) {
                    emitter.FastDispatchFill(current_location.Value(), block->entrypoint);
                    RecordFill(current_location.Value(), block->entrypoint, 2);
                }
                if (l0e) {
                    *l0e = L0Entry{current_location.Value(), block->entrypoint};
                }
                return block->entrypoint;
            }
            const u64 gen_at_miss = conf.shared_translations ? shared->invalidate_gen : 0;
            if (conf.shared_translations) {
                lock.unlock();
            }

            // System translation ends at a 4 KiB boundary. Track each lower
            // block, including single-step, pretranslated and faulting blocks.
            if (conf.system && conf.system_split_ttbr && conf.system_track_lower_ttbr0 &&
                !(current_location.Value() & (u64{1} << 55))) {
                auto& root = jit_state.lower_code_ttbr0[(current_location.Value() & A64::LocationDescriptor::el1_mask) != 0];
                if (!root) root = jit_state.system->ttbr0_el1;
            }
            // Sample only active-map misses. Share CLOCK_MONOTONIC with the host workload markers.
            if (profile_replay && (++profile.misses & ((1u << 17) - 1)) == 0) ReportReplayProfile();
            MissTimer miss_timer{profile_replay ? &profile.miss_ns : nullptr};
            if (!native_blocks.empty() && !emitter.aot_successors) {
                MissTimer replay_timer{profile_replay ? &profile.replay_ns : nullptr};
                if (const auto entry = TryNativeBlock(current_location)) return entry;
            }
            timespec t0;
            clock_gettime(CLOCK_MONOTONIC, &t0);

            // JIT Compile (unlocked when shared): MemoryReadCode must not need the shared mutex.
            const auto get_code = [this](u64 vaddr) -> std::optional<u32> {
                if (emitter.system_fetch) {
                    if (const auto* address = emitter.system_fetch(vaddr)) {
                        u32 instruction;
                        std::memcpy(&instruction, address, sizeof(instruction));
                        return instruction;
                    }
                }
                return conf.callbacks->MemoryReadCode(vaddr);
            };
            // x86Sim: hand-written objc_msgSend probe (no IR translate / no CallSVC).
            if (conf.inline_objc_msgsend != 0) {
                const A64::LocationDescriptor want{current_location};
                if (want.PC() == conf.inline_objc_msgsend && !want.SingleStepping()) {
                    if (conf.shared_translations) {
                        lock.lock();
                        if (auto block = emitter.GetBasicBlock(current_location))
                            return block->entrypoint;
                        if (shared->invalidate_gen != gen_at_miss) {
                            lock.unlock();
                            continue;
                        }
                    }
                    const auto descriptor = emitter.EmitInlineObjCMsgSend(current_location);
                    if (conf.shared_translations) {
                        shared->stats.blocks++;
                        shared->stats.guest_instructions += 8;
                        shared->stats.code_bytes += descriptor.size;
                    }
                    return descriptor.entrypoint;
                }
            }
            A64::TranslationOptions topts;
            topts.define_unpredictable_behaviour = conf.define_unpredictable_behaviour;
            topts.hook_hint_instructions = conf.hook_hint_instructions;
            topts.pauth = conf.pauth != nullptr;
            topts.system = conf.system != nullptr;
            topts.native_casp128 = conf.fastmem_pointer.has_value() || conf.memory_compare_exchange_128 != nullptr;
            topts.system_pair64 = conf.system && conf.system_pair64;
            topts.wall_clock_cntpct = conf.wall_clock_cntpct;
            topts.memory_read_code = get_code;
            topts.fuse_svc_ret = conf.fuse_svc_ret;
            NativeBlock native;
            IR::Block ir_block = TranslateBlock(current_location, get_code, topts, native);
            const size_t guest_instructions = ir_block.CycleCount();

            if (conf.shared_translations) {
                lock.lock();
                if (shared->invalidate_gen != gen_at_miss) {
                    // Memory may have changed; another thread may already have a valid block.
                    lock.unlock();
                    continue;
                }
                if (auto block = emitter.GetBasicBlock(current_location))
                    return block->entrypoint;
            }

            constexpr size_t MINIMUM_REMAINING_CODESIZE = 1 * 1024 * 1024;
            if (block_of_code.SpaceRemaining() < MINIMUM_REMAINING_CODESIZE) {
                // Shared code is never freed: other threads may be inside it (or return into it from native calls).
                ASSERT_MSG(!conf.shared_translations, "dynarmic: shared code cache full ({} bytes)", conf.code_cache_size);
                // Immediately evacuate cache
                invalidate_entire_cache = true;
                PerformRequestedCacheInvalidation(HaltReason::CacheInvalidation);
            }
            block_of_code.EnsureMemoryCommitted(MINIMUM_REMAINING_CODESIZE);

            const auto start_code = block_of_code.getCurr<const u8*>();
            // Emit may re-enter GetBlock via LookupBlock (block linking); recursive_mutex allows that.
            // The same byte-checked PA record and aging rule select the tier
            // whether its IR and prior count came from RAM or the disk store.
            ReemissionHistory<>::Result learned{};
            if (!native.instructions.empty()) learned = reemissions.observe(native.record_generation, native.reuse);
            const bool trained_memory = conf.system_run64 && native.record_generation &&
                                        learned.admission != NativeReuse::Unknown;
            const auto emitted = emitter.Emit(ir_block, trained_memory);
            const CodePtr entrypoint = emitted.entrypoint;
            if (!native.instructions.empty()) {
                native.block = emitted;
                if (learned.publish != NativeReuse::Unknown) {
                    conf.physical_ir_cache->ObserveReemission(native.key, native.record_generation, learned.publish);
                    if (profile_replay) ++profile.reemission_promotions;
                }
                const bool trained = native.trained;
                const auto reuse = learned.admission;
                const auto change = native_blocks.insert(current_location.Value(), std::move(native), reuse);
                if (trained && change != ReplaySet::Change::Bypass) ++profile.trained_admissions;
                if (profile_replay) {
                    if (change == ReplaySet::Change::Bypass) ++profile.bypasses;
                    else if (change == ReplaySet::Change::Replace) ++profile.replacements;
                    else ++profile.admissions;
                    if (change == ReplaySet::Change::Evict) ++profile.evictions;
                    profile.peak = std::max(profile.peak, native_blocks.size());
                }
            }
            timespec t1;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            shared->stats.blocks++;
            shared->stats.guest_instructions += guest_instructions;
            shared->stats.code_bytes += block_of_code.getCurr<const u8*>() - start_code;
            shared->stats.translate_ns += (t1.tv_sec - t0.tv_sec) * 1000000000ull + t1.tv_nsec - t0.tv_nsec;
            LiveBin(A64::LocationDescriptor{current_location}.PC(), guest_instructions, block_of_code.getCurr<const u8*>() - start_code);
            return entrypoint;
        }
    }

    A64JitState::CodeFlush PerformRequestedCacheInvalidation(HaltReason hr, bool returned_from_guest = false) {
        using Flush = A64JitState::CodeFlush;
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            using Range = boost::icl::discrete_interval<u64>;
            const bool suspend = jit_state.system_flush_pending == Flush::All && !invalidate_entire_cache && !native_blocks.empty();
            if (jit_state.system_flush_pending == Flush::All) invalidate_entire_cache = true;
            if (profile_replay && jit_state.system_flush_pending == Flush::Page) ++profile.page_flushes;
            if (profile_replay && jit_state.system_flush_pending == Flush::Lower) ++profile.lower_flushes;
            if (jit_state.system_flush_pending == Flush::Page) {
                const u64 page = jit_state.system_flush_page;
                invalid_cache_ranges.add(Range::closed(page, page + 4095));
            }
            if (jit_state.system_flush_pending == Flush::Lower) {
                // Stored PCs are sign-extended from 56 bits.
                invalid_cache_ranges.add(Range::closed(0, (u64{1} << 55) - 1));
            }
            const auto retired = invalidate_entire_cache ? Flush::All : jit_state.system_flush_pending;
            const bool broad = retired == Flush::Lower || retired == Flush::All;
            if (broad)
                jit_state.lower_code_ttbr0 = {};
            const bool reset_fetch = returned_from_guest && broad && jit_state.tlbi_retires_lower_fetch;
            jit_state.tlbi_retires_lower_fetch = false;
            jit_state.system_flush_pending = Flush::None;
            if (jit_state.fetch_fault_pc) {
                invalid_cache_ranges.add(Range::closed(*jit_state.fetch_fault_pc, *jit_state.fetch_fault_pc));
                jit_state.fetch_fault_pc.reset();
            }
            if (!invalidate_entire_cache && invalid_cache_ranges.empty()) {
                return Flush::None;
            }

            jit_state.ResetRSB();
            if (suspend) {
                if (profile_replay) ++profile.soft_flushes;
                emitter.SuspendSystemBlocks();
            } else if (invalidate_entire_cache) {
                if (profile_replay) ++profile.hard_flushes;
                // Explicit clears and slab pressure can overwrite every saved host address.
                native_blocks.clear();
                block_of_code.ClearCache();
                emitter.ClearCache();
                if (conf.on_upper_code_cleared) conf.on_upper_code_cleared(conf.callbacks);
            } else {
                emitter.InvalidateCacheRanges(invalid_cache_ranges);
            }
            invalid_cache_ranges.clear();
            invalidate_entire_cache = false;
            if (reset_fetch) {
                // Expire any fetch fills since the guest issued the TLBI.
                // Cache pressure can purge code with newly translated IR
                // still awaiting emission; never clear provenance there.
                auto& sys = *jit_state.system;
                ++sys.translation_generation;
                if (sys.tlb) sys.tlb->Select(sys.translation_generation, jit_state.pstate_control);
                sys.lower_fetch_may_span_pages = false;
            }
            return retired;
        }
        return Flush::None;
    }

    bool is_executing = false;
    size_t run_depth = 0;
    u64 rsb_invalidate_gen = 0;  // last shared->invalidate_gen we ResetRSB'd for

    // x86Sim Perf 1: a small direct-mapped cache in front of FastDispatchProbe, one per Jit (= per guest thread, so
    // no locking). GetBlock runs on every re-entry from the run loop (each native call returns through it) and on the
    // emitted dispatcher's misses; the shared FastDispatch table is megabytes of hashed slots, so ~half of the probe's
    // time was the load of a cold slot (11% of a cold Settings launch in the probe alone). The return sites of native
    // calls repeat, so a few KB per thread holds them. Tagged with shared->invalidate_gen (the RSB's lock-free check):
    // every invalidation bumps it, so the cache is dropped before any lookup after one, as the probe's own guarantee
    // (a thread that invalidated code never finds the old block afterwards). X86SIM_A64_GETBLOCK_L0=0 turns it off.
    struct L0Entry {
        u64 desc;
        CodePtr ep;
    };
    static constexpr size_t kL0 = 256;
    std::array<L0Entry, kL0> l0{};
    u64 l0_gen = ~0ull;
    const bool l0_on = !(std::getenv("X86SIM_A64_GETBLOCK_L0") && std::atoi(std::getenv("X86SIM_A64_GETBLOCK_L0")) == 0);
    L0Entry& L0Slot(u64 desc) { return l0[((desc >> 2) ^ (desc >> 11)) & (kL0 - 1)]; }

public:
    // Perf 1: GetBlock path counters in SharedStats, only with X86SIM_A64_PROFILE (relaxed atomic adds)
    static bool PerfCounters() {
        static const bool on = std::getenv("X86SIM_A64_PROFILE") != nullptr;
        return on;
    }
    static void Count(u64& c) { __atomic_fetch_add(&c, 1, __ATOMIC_RELAXED); }
    u64 CurrentPC() const { return jit_state.pc; }
    Jit::SharedStats& SharedStatsRef() {
        static Jit::SharedStats unshared;
        return shared ? shared->stats : unshared;
    }

private:

    std::shared_ptr<SharedCode> shared;
    const UserConfig& conf;
    // One executing owner per Jit. Decoding never keeps references into these buffers.
    std::vector<u8> physical_record;
    std::vector<IR::Inst*> physical_references;
    static constexpr size_t max_native_bytes = 512;
    ReplaySet native_blocks;
    ReemissionHistory<> reemissions;
    u64 native_replays = 0;
    const bool profile_replay = conf.physical_ir_cache && std::getenv("X86XNU_A64_CACHE_PROFILE");
    ReplayProfile profile;
    A64JitState jit_state;
    BlockOfCode& block_of_code;
    A64EmitX64& emitter;
    const Optimization::PolyfillOptions& polyfill_options;
    // x86Sim Speed 8: GetBlock probes/fills FastDispatch (default on since Speed 9; X86SIM_A64_GETBLOCK_FD=0 off). Declared after
    // conf (it reads it).
    const bool fd_fill = conf.HasOptimization(OptimizationFlag::FastDispatch) && A64EmitX64::GetBlockFillsFastDispatch();
    const bool fd_verify = std::getenv("X86SIM_A64_GETBLOCK_FD_VERIFY") != nullptr;
    struct FillRec {
        u64 desc;
        const void* code;
        u32 path, gen;
        int tid;
    };
    static constexpr u32 kFillRing = 1u << 16;
    static inline FillRec fill_ring[kFillRing];
    static inline std::atomic<u32> fill_ring_pos{0};
    void RecordFill(u64 desc, CodePtr code, u32 path) {
        if (!fd_verify) {
            return;
        }
        fill_ring[fill_ring_pos.fetch_add(1) % kFillRing] = {desc, code, path, static_cast<u32>(shared->invalidate_gen), static_cast<int>(gettid())};
    }

    bool invalidate_entire_cache = false;
    boost::icl::interval_set<u64> invalid_cache_ranges;
    std::mutex invalidation_mutex;
};

thread_local Jit::Impl* Jit::Impl::t_running __attribute__((tls_model("initial-exec"))) = nullptr;

// Perf 1 (X86SIM_A64_PROFILE): which guest PCs reach the dispatcher's C++ lookup, approximately (racy counts in a
// fixed open-addressed table; a full table stops recording new PCs)
namespace {
constexpr size_t kThunkTop = 8192;
struct ThunkPc {
    u64 pc;
    u64 n;
};
ThunkPc g_thunk_top[kThunkTop];
ThunkPc g_thunk_ra[kThunkTop];  // by the emitted call site (return address of the LookupBlock call)
void RecordThunkPc(u64 pc, ThunkPc* tab = g_thunk_top) {
    for (size_t i = (pc >> 2) * 0x9E3779B97F4A7C15ull >> 51, k = 0; k < 16; k++, i = (i + 1) & (kThunkTop - 1)) {
        u64 cur = __atomic_load_n(&tab[i].pc, __ATOMIC_RELAXED);
        if (cur == 0 && __atomic_compare_exchange_n(&tab[i].pc, &cur, pc, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            cur = pc;
        }
        if (cur == pc) {
            __atomic_fetch_add(&tab[i].n, 1, __ATOMIC_RELAXED);
            return;
        }
    }
}
}  // namespace

std::vector<std::pair<std::uint64_t, std::uint64_t>> Jit::TopThunkTargets(std::size_t n, bool callers) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> v;
    for (const auto& e : (callers ? g_thunk_ra : g_thunk_top)) {
        if (e.pc) {
            v.push_back({e.n, e.pc});
        }
    }
    std::sort(v.rbegin(), v.rend());
    if (v.size() > n) {
        v.resize(n);
    }
    return v;
}

CodePtr Jit::SharedCode::LookupBlockThunk(void*) {
    if (Jit::Impl::PerfCounters()) {
        Jit::Impl::Count(Jit::Impl::t_running->SharedStatsRef().thunk);
        RecordThunkPc(Jit::Impl::t_running->CurrentPC());
        RecordThunkPc(reinterpret_cast<u64>(__builtin_return_address(0)), g_thunk_ra);
    }
    return Jit::Impl::t_running->GetCurrentBlock();
}

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Jit::Impl>(this, conf, nullptr)) {}

Jit::Jit(UserConfig conf, std::shared_ptr<SharedCode> shared)
        : impl(std::make_unique<Jit::Impl>(this, conf, std::move(shared))) {}

Jit::~Jit() = default;

void Jit::Pretranslate(std::uint64_t location_descriptor) {
    impl->Pretranslate(location_descriptor);
}

bool Jit::PretranslateCollect(std::uint64_t location_descriptor, std::vector<std::uint64_t>& successors) {
    return impl->PretranslateCollect(location_descriptor, successors);
}

void Jit::BeginChunk(SharedCode& shared, std::uint64_t code_off) {
    shared.emitter.BeginChunk(code_off);
}

std::uint64_t Jit::ChunkCodeEnd(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return static_cast<std::uint64_t>(shared.block_of_code.getCurr<const std::uint8_t*>() -
                                      static_cast<const std::uint8_t*>(shared.block_of_code.GetCodeBegin()));
}

std::uint64_t Jit::CodeCapacity(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return static_cast<std::uint64_t>(shared.block_of_code.getCurr<const std::uint8_t*>() -
                                      static_cast<const std::uint8_t*>(shared.block_of_code.GetCodeBegin())) +
           shared.block_of_code.SpaceRemaining();
}

void Jit::DiscardCode(SharedCode& shared, std::uint64_t from_off, std::uint64_t to_off) {
    std::unique_lock lock{shared.mutex()};
    auto* b = static_cast<std::uint8_t*>(const_cast<void*>(shared.block_of_code.GetCodeBegin()));
    const std::uint64_t lo = (reinterpret_cast<std::uint64_t>(b + from_off) + 4095) & ~4095ull;
    const std::uint64_t hi = reinterpret_cast<std::uint64_t>(b + to_off) & ~4095ull;
    if (hi > lo) {
        madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_DONTNEED);
    }
}

std::size_t Jit::SaveChunk(SharedCode& shared, const std::string& path, const std::uint8_t cache_uuid[16], std::uint64_t build_id,
                           std::uint64_t cache_lo, std::uint64_t cache_hi, std::uint64_t code_off) {
    return shared.emitter.SaveChunk(path, cache_uuid, build_id, cache_lo, cache_hi, code_off);
}

void Jit::SetConstantPoolRegion(SharedCode& shared, const std::vector<std::uint8_t>& pool, std::size_t region_off) {
    shared.emitter.SetConstantPoolRegion(pool, region_off);
}

std::size_t Jit::ConstantPoolUsed(SharedCode& shared) {
    std::unique_lock lock{shared.mutex()};
    return shared.block_of_code.GetConstantPoolUsedBytes();
}

std::vector<std::uint8_t> Jit::ReadPersistentPool(const std::string& path) {
    return A64EmitX64::ReadPersistentPool(path);
}

std::vector<std::uint64_t> Jit::ReadPersistentDescriptors(const std::string& path, const std::uint8_t cache_uuid[16],
                                                          std::uint64_t build_id) {
    return A64EmitX64::ReadPersistentDescriptors(path, cache_uuid, build_id);
}

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateSystemTranslations() {
    impl->InvalidateSystemTranslations();
}

bool Jit::InvalidateSystemTranslationsForLowerVA() {
    return impl->InvalidateSystemTranslations(true);
}

bool Jit::InvalidateSystemTranslationsForLowerPage(u64 va) {
    return impl->InvalidateSystemTranslations(true, va);
}

bool Jit::InvalidateSystemTranslationsForUpperPage(u64 va) {
    return impl->InvalidateSystemTranslationsForUpperPage(va);
}

void Jit::InvalidateCacheRange(u64 start_address, size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

u64 Jit::GetSP() const {
    return impl->GetSP();
}

void Jit::SetSP(u64 value) {
    impl->SetSP(value);
}

u64 Jit::GetPC() const {
    return impl->GetPC();
}

void Jit::SetPC(u64 value) {
    impl->SetPC(value);
}

std::optional<std::uint64_t> Jit::GuestBlockAtHostAddress(std::uint64_t rip) {
    return impl->GuestBlockAtHostAddress(rip);
}

void Jit::LoadPinnedFromHost(const std::uint64_t host[4]) {
    impl->LoadPinnedFromHost(host);
}

void Jit::StorePinnedToHost(std::uint64_t host[4]) const {
    impl->StorePinnedToHost(host);
}

const void* Jit::ForceReturnAddress() const {
    return impl->ForceReturnAddress();
}

Jit::StatePointers Jit::GetStatePointers() {
    return impl->GetStatePointers();
}

u64 Jit::GetRegister(size_t index) const {
    return impl->GetRegister(index);
}

void Jit::SetRegister(size_t index, u64 value) {
    impl->SetRegister(index, value);
}

std::array<u64, 31> Jit::GetRegisters() const {
    return impl->GetRegisters();
}

void Jit::SetRegisters(const std::array<u64, 31>& value) {
    impl->SetRegisters(value);
}

Vector Jit::GetVector(size_t index) const {
    return impl->GetVector(index);
}

void Jit::SetVector(size_t index, Vector value) {
    impl->SetVector(index, value);
}

std::array<Vector, 32> Jit::GetVectors() const {
    return impl->GetVectors();
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    impl->SetVectors(value);
}

u32 Jit::GetFpcr() const {
    return impl->GetFpcr();
}

void Jit::SetFpcr(u32 value) {
    impl->SetFpcr(value);
}

u32 Jit::GetFpsr() const {
    return impl->GetFpsr();
}

void Jit::SetFpsr(u32 value) {
    impl->SetFpsr(value);
}

u32 Jit::GetPstate() const {
    return impl->GetPstate();
}

void Jit::SetPstate(u32 value) {
    impl->SetPstate(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

void Jit::DumpDisassembly() const {
    return impl->DumpDisassembly();
}

std::vector<std::string> Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64
