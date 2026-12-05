/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "dynarmic/interface/optimization_flags.h"
#include "dynarmic/interface/A64/physical_ir_cache.h"
#include "dynarmic/interface/A64/system_tlb.h"

namespace Dynarmic {
class ExclusiveMonitor;
}  // namespace Dynarmic

namespace Dynarmic {
namespace A64 {

using VAddr = std::uint64_t;

/// Diagnostic classification of an accepted inner-shareable EL1 TLBI.
/// UpperVa identifies the supported canonical 4 KiB geometry; it does not
/// change the full invalidation performed by the decoder.
enum class SystemRun64 : std::uint32_t { Read, Write, LastRead, LastWrite };

enum class SystemTlbiClass {
    VmAll, Asid, LowerVa, UpperVa, ReservedOperand, TtlHint,
    UnsupportedRegime, UnsupportedGranule, UnsupportedWidth, NonCanonicalVa, Other
};

using Vector = std::array<std::uint64_t, 2>;
static_assert(sizeof(Vector) == sizeof(std::uint64_t) * 2, "Vector must be 128 bits in size");

enum class Exception {
    /// An UndefinedFault occured due to executing instruction with an unallocated encoding
    UnallocatedEncoding,
    /// An UndefinedFault occured due to executing instruction containing a reserved value
    ReservedValue,
    /// An unpredictable instruction is to be executed. Implementation-defined behaviour should now happen.
    /// This behaviour is up to the user of this library to define.
    /// Note: Constraints on unpredictable behaviour are specified in the ARMv8 ARM.
    UnpredictableInstruction,
    /// A WFI instruction was executed. You may now enter a low-power state. (Hint instruction.)
    WaitForInterrupt,
    /// A WFE instruction was executed. You may now enter a low-power state if the event register is clear. (Hint instruction.)
    WaitForEvent,
    /// A SEV instruction was executed. The event register of all PEs should be set. (Hint instruction.)
    SendEvent,
    /// A SEVL instruction was executed. The event register of the current PE should be set. (Hint instruction.)
    SendEventLocal,
    /// A YIELD instruction was executed. (Hint instruction.)
    Yield,
    /// A BRK instruction was executed. (Hint instruction.)
    Breakpoint,
    /// Attempted to execute a code block at an address for which MemoryReadCode returned std::nullopt.
    /// (Intended to be used to emulate memory protection faults.)
    NoExecuteFault,
};

enum class DataCacheOperation {
    /// DC CISW
    CleanAndInvalidateBySetWay,
    /// DC CIVAC
    CleanAndInvalidateByVAToPoC,
    /// DC CSW
    CleanBySetWay,
    /// DC CVAC
    CleanByVAToPoC,
    /// DC CVAU
    CleanByVAToPoU,
    /// DC CVAP
    CleanByVAToPoP,
    /// DC ISW
    InvalidateBySetWay,
    /// DC IVAC
    InvalidateByVAToPoC,
    /// DC ZVA
    ZeroByVA,
};

enum class InstructionCacheOperation {
    /// IC IVAU
    InvalidateByVAToPoU,
    /// IC IALLU
    InvalidateAllToPoU,
    /// IC IALLUIS
    InvalidateAllToPoUInnerSharable
};

struct UserCallbacks {
    virtual ~UserCallbacks() = default;

    // All reads through this callback are 4-byte aligned.
    // Memory must be interpreted as little endian.
    virtual std::optional<std::uint32_t> MemoryReadCode(VAddr vaddr) { return MemoryRead32(vaddr); }

    // Reads through these callbacks may not be aligned.
    virtual std::uint8_t MemoryRead8(VAddr vaddr) = 0;
    virtual std::uint16_t MemoryRead16(VAddr vaddr) = 0;
    virtual std::uint32_t MemoryRead32(VAddr vaddr) = 0;
    virtual std::uint64_t MemoryRead64(VAddr vaddr) = 0;
    /// x86Sim: the current value of a 64-bit slot the code loads a branch target from (an import stub's GOT entry),
    /// or nullopt when it cannot be read safely. Used only for guarded direct links (A64StubLinkPass).
    virtual std::optional<std::uint64_t> MemoryReadConstant64(VAddr) { return std::nullopt; }
    virtual Vector MemoryRead128(VAddr vaddr) = 0;

    // Writes through these callbacks may not be aligned.
    virtual void MemoryWrite8(VAddr vaddr, std::uint8_t value) = 0;
    virtual void MemoryWrite16(VAddr vaddr, std::uint16_t value) = 0;
    virtual void MemoryWrite32(VAddr vaddr, std::uint32_t value) = 0;
    virtual void MemoryWrite64(VAddr vaddr, std::uint64_t value) = 0;
    virtual void MemoryWrite128(VAddr vaddr, Vector value) = 0;

    // Writes through these callbacks may not be aligned.
    virtual bool MemoryWriteExclusive8(VAddr /*vaddr*/, std::uint8_t /*value*/, std::uint8_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive16(VAddr /*vaddr*/, std::uint16_t /*value*/, std::uint16_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive32(VAddr /*vaddr*/, std::uint32_t /*value*/, std::uint32_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive64(VAddr /*vaddr*/, std::uint64_t /*value*/, std::uint64_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive128(VAddr /*vaddr*/, Vector /*value*/, Vector /*expected*/) { return false; }

    // If this callback returns true, the JIT will assume MemoryRead* callbacks will always
    // return the same value at any point in time for this vaddr. The JIT may use this information
    // in optimizations.
    // A conservative implementation that always returns false is safe.
    virtual bool IsReadOnlyMemory(VAddr /*vaddr*/) { return false; }

    /// The interpreter must execute exactly num_instructions starting from PC.
    virtual void InterpreterFallback(VAddr pc, size_t num_instructions) = 0;

    // This callback is called whenever a SVC instruction is executed.
    virtual void CallSVC(std::uint32_t swi) = 0;

    virtual void ExceptionRaised(VAddr pc, Exception exception) = 0;
    virtual void DataCacheOperationRaised(DataCacheOperation /*op*/, VAddr /*value*/) {}
    virtual void InstructionCacheOperationRaised(InstructionCacheOperation /*op*/, VAddr /*value*/) {}
    virtual void InstructionSynchronizationBarrierRaised() {}

    // Timing-related callbacks
    // ticks ticks have passed
    virtual void AddTicks(std::uint64_t ticks) = 0;
    // How many more ticks am I allowed to execute?
    virtual std::uint64_t GetTicksRemaining() = 0;
    // Get value in the emulated counter-timer physical count register.
    virtual std::uint64_t GetCNTPCT() = 0;
    /// Return PAR_EL1 for a system-mode AT probe, without performing a memory
    /// access or installing a translation. An absent callback leaves AT undefined.
    virtual std::optional<std::uint64_t> AddressTranslate(VAddr, bool /* user */, bool /* write */) {
        return std::nullopt;
    }
};

// x64 per-vCPU IMPDEF pointer authentication. The owner keeps this state
// alive for the lifetime of its Jit, and updates keys only between runs.
struct PAuthState {
    std::array<Vector, 5> keys{};  // IA, IB, DA, DB, GA, low lane first
    std::uint64_t sctlr = 0;
    std::uint64_t esr_el1 = 0;
};

/// Per-vCPU EL1 system registers for the x64 system-mode backend. The owner
/// supplies one instance for the lifetime of its Jit. The currently selected
/// stack pointer lives in Jit::GetSP(); the inactive bank lives here.
struct SystemRegisters {
    std::uint64_t sp_el0 = 0, sp_el1 = 0;
    std::uint64_t tpidr_el0 = 0, tpidrro_el0 = 0, tpidr_el1 = 0;
    std::uint64_t vbar_el1 = 0, elr_el1 = 0, spsr_el1 = 0;
    std::uint64_t esr_el1 = 0, far_el1 = 0;
    std::uint64_t par_el1 = 0;
    std::uint64_t ttbr0_el1 = 0, ttbr1_el1 = 0, tcr_el1 = 0;
    std::uint64_t sctlr_el1 = 0, mair_el1 = 0, mpidr_el1 = 0;
    std::uint64_t aprr_el0 = 0;
    std::optional<std::uint64_t> ic_physical_line;
    std::uint32_t cntkctl_el1 = 0;
    std::uint32_t contextidr_el1 = 0;
    std::uint32_t csselr_el1 = 0;
    // Asserted external interrupt lines as reported in ISR_EL1 (A, I, F).
    std::uint32_t interrupt_status = 0;
    struct Timer {
        std::uint64_t compare = 0;
        std::uint32_t control = 0;
    };
    Timer physical_timer, virtual_timer;
    // On a failed data access the memory callback sets both fields, then
    // halts with MemoryAbort. The JIT supplies the precise faulting PC.
    struct Abort { std::uint64_t address; std::uint32_t syndrome; };
    std::optional<Abort> data_abort;
    std::uint16_t hypercall_imm = 0; // Valid on HaltReason::Hypercall.
    /// Changes whenever cached VA translations must be discarded by the MMU.
    std::uint64_t translation_generation = 1;
    /// Optional per-vCPU RAM page cache. Set at Jit construction; keep it and
    /// its backing memory alive for the lifetime of the private translation cache.
    SystemTlb* tlb = nullptr;
    /// Valid at a TLBI halt. The VA operand selects TTBR0 under the
    /// issuer's current system_split_ttbr regime. ASID-only TLBI has no VA.
    bool tlbi_lower_va = false;
    /// Valid at a TLBI halt. The VA operand selects TTBR1 under the
    /// issuer's current system_split_ttbr regime.
    bool tlbi_upper_va = false;
    /// Canonical 4 KiB page VA when tlbi_lower_va or tlbi_upper_va is true.
    std::uint64_t tlbi_va = 0;
    /// With system_precise_lower_tlbi, the embedder sets this on any lower
    /// instruction fetch from a block, contiguous, faulting or unknown mapping,
    /// before caching a pointer or translating code. Sticky across EL/ASID
    /// switches and page invalidations. Only the owning Jit may clear it.
    bool lower_fetch_may_span_pages = false;
};

struct UserConfig {
    UserCallbacks* callbacks;

    size_t processor_id = 0;
    ExclusiveMonitor* global_monitor = nullptr;

    /// This selects other optimizations than can't otherwise be disabled by setting other
    /// configuration options. This includes:
    /// - IR optimizations
    /// - Block linking optimizations
    /// - RSB optimizations
    /// This is intended to be used for debugging.
    OptimizationFlag optimizations = all_safe_optimizations;

    bool HasOptimization(OptimizationFlag f) const {
        if (!unsafe_optimizations) {
            f &= all_safe_optimizations;
        }
        return (f & optimizations) != no_optimizations;
    }

    /// This enables unsafe optimizations that reduce emulation accuracy in favour of speed.
    /// For safety, in order to enable unsafe optimizations you have to set BOTH this flag
    /// AND the appropriate flag bits above.
    /// The prefered and tested mode for this library is with unsafe optimizations disabled.
    bool unsafe_optimizations = false;

    /// When set to true, UserCallbacks::DataCacheOperationRaised will be called when any
    /// data cache instruction is executed. Notably DC ZVA will not implicitly do anything.
    /// When set to false, UserCallbacks::DataCacheOperationRaised will never be called.
    /// Executing DC ZVA in this mode will result in zeros being written to memory.
    bool hook_data_cache_operations = false;

    /// When set to true, UserCallbacks::InstructionSynchronizationBarrierRaised will be
    /// called when an ISB instruction is executed.
    /// When set to false, ISB will be treated as a NOP instruction.
    bool hook_isb = false;

    /// When set to true, UserCallbacks::ExceptionRaised will be called when any hint
    /// instruction is executed.
    bool hook_hint_instructions = false;

    /// Counter-timer frequency register. The value of the register is not interpreted by
    /// dynarmic.
    std::uint32_t cntfrq_el0 = 600000000;

    /// CTR_EL0<27:24> is log2 of the cache writeback granule in words.
    /// CTR_EL0<23:20> is log2 of the exclusives reservation granule in words.
    /// CTR_EL0<19:16> is log2 of the smallest data/unified cacheline in words.
    /// CTR_EL0<15:14> is the level 1 instruction cache policy.
    /// CTR_EL0<3:0> is log2 of the smallest instruction cacheline in words.
    std::uint32_t ctr_el0 = 0x8444c004;

    /// System-mode CPU identification and cache geometry. The default is a
    /// software CPU with separate 32 KiB L1s and one unified 512 KiB L2,
    /// eight ways and 64-byte lines. Index CCSIDR by the CSSELR level and InD.
    std::uint32_t midr_el1 = 0x000f0000;
    /// Stage-one address translation provided by the system memory callbacks.
    /// Default: 48-bit PA, 16-bit ASIDs and a 4 KiB translation granule.
    std::uint64_t id_aa64mmfr0_el1 = (0xfu << 24) | (2u << 4) | 5u;
    std::uint32_t clidr_el1 = (2u << 27) | (2u << 24) | (2u << 21) | (4u << 3) | 3u;
    std::array<std::uint32_t, 16> ccsidr_el1{
        (63u << 13) | (7u << 3) | 2u, (63u << 13) | (7u << 3) | 2u,
        (1023u << 13) | (7u << 3) | 2u,
    };

    /// DCZID_EL0<3:0> is log2 of the block size in words
    /// DCZID_EL0<4> is 0 if the DC ZVA instruction is permitted.
    std::uint32_t dczid_el0 = 4;

    /// Pointer to where TPIDRRO_EL0 is stored. This pointer will be inserted into
    /// emitted code.
    const std::uint64_t* tpidrro_el0 = nullptr;

    /// Pointer to where TPIDR_EL0 is stored. This pointer will be inserted into
    /// emitted code.
    std::uint64_t* tpidr_el0 = nullptr;

    /// Pointer to the page table which we can use for direct page table access.
    /// If an entry in page_table is null, the relevant memory callback will be called.
    /// If page_table is nullptr, all memory accesses hit the memory callbacks.
    void** page_table = nullptr;
    /// Declares how many valid address bits are there in virtual addresses.
    /// Determines the size of page_table. Valid values are between 12 and 64 inclusive.
    /// This is only used if page_table is not nullptr.
    size_t page_table_address_space_bits = 36;
    /// Masks out the first N bits in host pointers from the page table.
    /// The intention behind this is to allow users of Dynarmic to pack attributes in the
    /// same integer and update the pointer attribute pair atomically.
    /// If the configured value is 3, all pointers will be forcefully aligned to 8 bytes.
    int page_table_pointer_mask_bits = 0;
    /// Determines what happens if the guest accesses an entry that is off the end of the
    /// page table. If true, Dynarmic will silently mirror page_table's address space. If
    /// false, accessing memory outside of page_table bounds will result in a call to the
    /// relevant memory callback.
    /// This is only used if page_table is not nullptr.
    bool silently_mirror_page_table = true;
    /// Determines if the pointer in the page_table shall be offseted locally or globally.
    /// 'false' will access page_table[addr >> bits][addr & mask]
    /// 'true'  will access page_table[addr >> bits][addr]
    /// Note: page_table[addr >> bits] will still be checked to verify active pages.
    ///       So there might be wrongly faulted pages which maps to nullptr.
    ///       This can be avoided by carefully allocating the memory region.
    bool absolute_offset_page_table = false;
    /// Determines if we should detect memory accesses via page_table that straddle are
    /// misaligned. Accesses that straddle page boundaries will fallback to the relevant
    /// memory callback.
    /// This value should be the required access sizes this applies to ORed together.
    /// To detect any access, use: 8 | 16 | 32 | 64 | 128.
    std::uint8_t detect_misaligned_access_via_page_table = 0;
    /// Determines if the above option only triggers when the misalignment straddles a
    /// page boundary.
    bool only_detect_misalignment_via_page_table_on_page_boundary = false;

    /// Fastmem Pointer
    /// This should point to the beginning of a 2^page_table_address_space_bits bytes
    /// address space which is in arranged just like what you wish for emulated memory to
    /// be. If the host page faults on an address, the JIT will fallback to calling the
    /// MemoryRead*/MemoryWrite* callbacks.
    std::optional<uintptr_t> fastmem_pointer = std::nullopt;
    /// Determines if instructions that pagefault should cause recompilation of that block
    /// with fastmem disabled.
    /// Recompiled code will use the page_table if this is available, otherwise memory
    /// accesses will hit the memory callbacks.
    bool recompile_on_fastmem_failure = true;
    /// Declares how many valid address bits are there in virtual addresses.
    /// Determines the size of fastmem arena. Valid values are between 12 and 64 inclusive.
    /// This is only used if fastmem_pointer is set.
    size_t fastmem_address_space_bits = 36;
    /// Determines what happens if the guest accesses an entry that is off the end of the
    /// fastmem arena. If true, Dynarmic will silently mirror fastmem's address space. If
    /// false, accessing memory outside of fastmem bounds will result in a call to the
    /// relevant memory callback.
    /// This is only used if fastmem_pointer is set.
    bool silently_mirror_fastmem = true;
    /// x86Sim (RAM 3): the host checks the address range. With fastmem_pointer == 0 (guest address == host address)
    /// and fastmem_address_space_bits == 47 on x86-64, an address with any of bits 47-63 set is non-canonical (#GP) or
    /// kernel space: the access faults and the fastmem fault handler calls the callback. No inline check, no
    /// out-of-line stub, no r13 base (r13 becomes an allocatable register). Ignored when silently_mirror_fastmem.
    bool fastmem_unchecked = false;

    /// Determines if we should use the above fastmem_pointer for exclusive reads and
    /// writes. On x64, dynarmic currently relies on x64 cmpxchg semantics which may not
    /// provide fully accurate emulation.
    bool fastmem_exclusive_access = false;
    /// Determines if exclusive access instructions that pagefault should cause
    /// recompilation of that block with fastmem disabled. Recompiled code will use memory
    /// callbacks.
    bool recompile_on_exclusive_fastmem_failure = true;

    /// This option relates to translation. Generally when we run into an unpredictable
    /// instruction the ExceptionRaised callback is called. If this is true, we define
    /// definite behaviour for some unpredictable instructions.
    bool define_unpredictable_behaviour = false;

    /// HACK:
    /// This tells the translator a wall clock will be used, thus allowing it
    /// to avoid writting certain unnecessary code only needed for cycle timers.
    bool wall_clock_cntpct = false;

    /// This allows accurately emulating protection fault handlers. If true, we check
    /// for exit after every data memory access by the emulated program.
    bool check_halt_on_memory_access = false;

    /// This option allows you to disable cycle counting. If this is set to false,
    /// AddTicks and GetTicksRemaining are never called, and no cycle counting is done.
    bool enable_cycle_counting = true;

    // Minimum size is about 8MiB. Maximum size is about 128MiB (arm64 host) or 2GiB (x64 host).
    // Maximum size is limited by the maximum length of a x86_64 / arm64 jump.
    size_t code_cache_size = 128 * 1024 * 1024;  // bytes

    /// x86Sim: the translation cache is shared by several Jits (one per thread) through Jit::MakeSharedCode.
    /// Emitted code then takes tpidr_el0/tpidrro_el0 and the exclusive monitor slot (processor_id) from the running
    /// Jit's state, the fast dispatch table and block links are updated with atomic stores, and code is never freed
    /// while the process runs (invalidation only unlinks blocks). callbacks must not depend on which Jit runs.
    bool shared_translations = false;

    /// x86Sim: an "svc; ret" thunk block skips PushRSB and ends in FastDispatchHint (not PopRSBHint, which is
    /// ReturnFromRunCode with RSB off), so the ret block runs without leaving Run(). Frontend only.
    bool fuse_svc_ret = false;

    /// x86Sim: import stubs link directly to their GOT slot's current target, guarded (A64StubLinkPass).
    bool link_import_stubs = false;

    /// x86Sim Perf 8: blocks starting in [persist_svc_lo, persist_svc_hi) call CallSVC through the callbacks object's
    /// vtable (`this` relocated, no host function address embedded), so an svc thunk block there can be persisted.
    /// The embedder guarantees the code there is the same in every process (the libsystem stub dylibs).
    std::uint64_t persist_svc_lo = 0, persist_svc_hi = 0;

    /// x86Sim Perf 14: guest registers kept in host r12, r13, r14, rbp across blocks (0-30: Xn, 31: SP, 32: NZCV;
    /// -1: none).
    /// Stored to / loaded from the JitState around everything that reads guest registers from C++ (svc, exceptions,
    /// the interpreter, memory fallbacks, every exit to the dispatcher's caller) and loaded on RunCode entry.
    std::array<std::int8_t, 4> pinned_regs{-1, -1, -1, -1};

    /// x86Sim Perf 9: when false, a LinkBlock to a higher PC than its block's start does not check halt_reason (the
    /// backward links of every cycle still do).
    bool halt_check_all_links = false;

    /// x86Sim: when non-zero, the block at this guest PC is emitted as a hand-written x86 objc_msgSend
    /// cache probe (no A64 translate, no CallSVC). Hits FastDispatch to the IMP; misses go to uncached.
    std::uint64_t inline_objc_msgsend = 0;
    std::uint64_t inline_objc_uncached = 0;
    std::uint64_t inline_objc_tagged = 0;
    /// Optional atomic hit/miss counters (64-bit) updated with lock inc from the probe.
    std::uint64_t* inline_objc_hit_counter = nullptr;
    std::uint64_t* inline_objc_miss_counter = nullptr;

    /// Internal use only
    bool very_verbose_debugging_output = false;

    /// Enable the x64 AES-NI PAuth profile with per-vCPU keys and FPAC syndrome.
    PAuthState* pauth = nullptr;
    SystemRegisters* system = nullptr;
    /// System callbacks select TTBR0 or TTBR1 by VA bit 55. A TTBR0 write
    /// and lower-VA TLBI cannot change upper VA code. SCTLR PAuth enable bits affect only
    /// the runtime PAuth operations. Other callbacks retain full invalidation.
    bool system_split_ttbr = false;

    /// x64 CASP without fastmem. Atomically compare and exchange 16 guest bytes
    /// with acquire/release ordering, returning the observed pair in expected.
    /// Check alignment and write access even on mismatch. On a fault, signal
    /// MemoryAbort with check_halt_on_memory_access enabled. If omitted, CASP
    /// without fastmem is passed to InterpreterFallback.
    void (*memory_compare_exchange_128)(UserCallbacks*, VAddr, Vector& expected, const Vector& desired) = nullptr;

    /// With system_split_ttbr, retain lower code across a temporary TTBR0
    /// switch if its EL never uses the other root. The embedder must report
    /// changes to inactive mappings or instructions via TLBI, IC or host
    /// invalidation before execution resumes under the same TTBR0 and ASID.
    bool system_track_lower_ttbr0 = false;

    /// With system_split_ttbr, every lower fetch in this private x64 system
    /// Jit is covered by lower_fetch_may_span_pages, including fetch TLB hits
    /// via their original fills. Otherwise a VA TLBI must retire all lower code.
    bool system_precise_lower_tlbi = false;

    /// With system_split_ttbr, query whether any upper instruction fetch since
    /// the last hard cache clear may have covered the canonical 4 KiB page_va.
    bool (*upper_exec_covers_page)(UserCallbacks* cb, VAddr page_va) = nullptr;
    /// Invoked only when all upper native code is actually discarded (hard clear).
    void (*on_upper_code_cleared)(UserCallbacks* cb) = nullptr;
    /// If no upper block/contiguous TLB fill in the current translation_generation
    /// covers canonical 4 KiB page_va, invalidate only page_va from the embedder's
    /// SystemTlb and return true; otherwise return false so the caller bumps
    /// translation_generation.
    bool (*invalidate_upper_tlb_page)(UserCallbacks* cb, VAddr page_va) = nullptr;
    /// For a VA TLBI of a lower 4 KiB page under a 4 KiB TTBR0 granule: if no
    /// lower block mapping in the current translation_generation can cover it,
    /// invalidate only page_va from the embedder's SystemTlb and return true;
    /// otherwise return false so the caller bumps translation_generation.
    /// Code retirement for the page is unchanged.
    bool (*invalidate_lower_tlb_page)(UserCallbacks* cb, VAddr page_va) = nullptr;
    /// With system_split_ttbr, query whether any upper execute fetch or upper TLB
    /// fill in the current translation_generation used a non-global (nG=1) descriptor.
    bool (*upper_has_nonglobal)(UserCallbacks* cb) = nullptr;

    /// Optional private x64 system Jit checkpoint. The embedder owns this
    /// word for the Jit's lifetime. A nonzero value returns from Run at the
    /// next normal translated block entry with its PC and registers intact.
    /// Step always executes its instruction. Only the embedder clears the word.
    const std::atomic<std::uint32_t>* system_checkpoint_request = nullptr;

    /// On x64 in system mode, report a completed TLBI with LocalTLBI or
    /// InnerShareableTLBI in addition to CacheInvalidation. The PC points to
    /// the following instruction. For an inner-shareable operation the host
    /// must synchronize peers before resuming this vCPU.
    bool hook_tlbi = false;

    /// Optionally implement exclusive operations in the backing memory's
    /// physical address space. Callbacks own reservation invalidation on all
    /// writes and return false for an unsuccessful store. The JIT continues
    /// to enforce the local CLREX/exception state.
    struct ExclusiveCallbacks {
        void (*read)(UserCallbacks*, VAddr, void* value, std::size_t bytes);
        bool (*write)(UserCallbacks*, VAddr, const void* value, std::size_t bytes);
    };
    const ExclusiveCallbacks* memory_exclusive = nullptr;

    /// Optional synchronized scalar LSE operations for callback memory.
    /// RMW's immediate is (operation << 4) | log2(bytes) as encoded by
    /// AtomicMemOp, with operation 8 for SWP. Both return the old value.
    std::uint64_t (*memory_atomic_rmw)(UserCallbacks*, VAddr, std::uint64_t operand, std::uint64_t immediate) = nullptr;
    std::uint64_t (*memory_atomic_cas)(UserCallbacks*, VAddr, std::uint64_t expected, std::uint64_t desired, std::uint64_t log2_bytes) = nullptr;

    /// On x64, IC IALLUIS completes local code invalidation and stops with
    /// InnerShareableIC before the next instruction. The owner must retire
    /// peers' instruction translations before resuming the issuer.
    // A system embedder can resolve IC IVAU through its data walker. Return a
    // guest ESR on failure. On success the owner receives the aligned physical
    // line and an InnerShareableIC halt, even in a single-vCPU machine.
    std::uint32_t (*resolve_ic)(UserCallbacks*, VAddr, std::uint64_t*) = nullptr;
    // Apple EL0 JIT permissions. Invoked only when the effective slot changes.
    void (*aprr_changed)(UserCallbacks*) = nullptr;
    bool hook_ic_ialluis = false;

    /// Optional observer of accepted x64 system-mode TLBI ...IS instructions.
    /// Receives the instruction PC, original instruction and Rt value.
    void (*observe_tlbi_is)(UserCallbacks*, VAddr, std::uint32_t, std::uint64_t, SystemTlbiClass) = nullptr;
    PhysicalIRCache* physical_ir_cache = nullptr;
    // Copy bytes from the current PC under the VM memory lock after checking execute access.
    // The callback fills guest_pa, PAC and page mode; the JIT supplies location.
    bool (*physical_ir_fetch)(UserCallbacks*, VAddr, PhysicalIRKey&, std::uint8_t*, size_t bytes) = nullptr;
    // x64 system memory. Transfer the two elements of a 64-bit GPR LDP/STP
    // under one RAM lock, preserving element fault order and partial stores.
    void (*system_pair64)(UserCallbacks*, VAddr, Vector&, bool write) = nullptr;
    // Repeated, byte-checked blocks only. A run ends before any other
    // callback or control transfer. The owner must release on a fault.
    bool system_single_read64 = false; // LastRead can also serve one isolated trained scalar load.
    std::uint64_t (*system_run64)(UserCallbacks*, VAddr, std::uint64_t value, SystemRun64) = nullptr;
    void (*system_pair_run64)(UserCallbacks*, VAddr, Vector&, SystemRun64) = nullptr;
};

}  // namespace A64
}  // namespace Dynarmic
