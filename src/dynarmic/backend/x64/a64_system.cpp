// SPDX-License-Identifier: 0BSD
#include <cstring>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic::Backend::X64 {
namespace {
constexpr u32 nzcv = 0xf0000000;
constexpr u32 daif = 0x3c0;
constexpr u32 pan = 1u << 22;
constexpr u32 il = 1u << 20;
constexpr u32 span = 1u << 23;
constexpr u32 esr_il = 1u << 25;
constexpr u32 el1h = 5;

constexpr u32 Encoding(u32 op0, u32 op1, u32 crn, u32 crm, u32 op2) {
    return op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2;
}

A64::SystemTlbiClass ClassifyTlbiForTrace(u32 op2, u64 operand, bool lower_va,
                                           const A64::SystemRegisters& sys, bool split_ttbr) {
    using Kind = A64::SystemTlbiClass;
    if (op2 == 0) return Kind::VmAll;
    if (op2 == 2) return Kind::Asid;
    if (lower_va) return Kind::LowerVa;
    if ((op2 == 3 || op2 == 7) && (operand >> 48)) return Kind::ReservedOperand;
    if ((operand >> 44) & 15) return Kind::TtlHint;
    if (!split_ttbr || !(sys.sctlr_el1 & 1) || ((sys.tcr_el1 >> 59) & 1)) return Kind::UnsupportedRegime;

    constexpr u64 page_mask = (u64{1} << 44) - 1; // VA[55:12] in the operand
    const u64 page = operand & page_mask;
    const bool upper = (page >> 43) != 0;
    const unsigned tg = (sys.tcr_el1 >> (upper ? 30 : 14)) & 3;
    if (tg != (upper ? 2u : 0u)) return Kind::UnsupportedGranule;
    const unsigned size = (sys.tcr_el1 >> (upper ? 16 : 0)) & 63;
    if (size < 16 || size > 48) return Kind::UnsupportedWidth;
    const u64 offset = upper ? (~page & page_mask) : page;
    if (offset >= (u64{1} << (64 - size - 12))) return Kind::NonCanonicalVa;
    return upper ? Kind::UpperVa : Kind::Other;
}

constexpr u32 CounterReadEnableMask(u32 encoding) {
    switch (encoding) {
    case Encoding(3, 3, 14, 0, 0): return 3; // CNTFRQ_EL0: either count enabled
    case Encoding(3, 3, 14, 0, 1):           // CNTPCT_EL0
    case Encoding(3, 3, 14, 0, 5): return 1; // CNTPCTSS_EL0
    case Encoding(3, 3, 14, 0, 2):           // CNTVCT_EL0
    case Encoding(3, 3, 14, 0, 6): return 2; // CNTVCTSS_EL0
    default: return 0;
    }
}

// TVAL is a signed 32-bit offset on writes and a low-32-bit view of CVAL
// minus the current count on reads. IMASK gates the interrupt output, not ISTATUS.
u64 AccessTimer(A64::SystemRegisters::Timer& timer, u32 field, bool read, u64 source, u64 now) {
    switch (field) {
    case 0: // TVAL
        if (!read) timer.compare = now + static_cast<s32>(source);
        return static_cast<u32>(timer.compare - now);
    case 1: // CTL
        if (!read) timer.control = static_cast<u32>(source) & 3;
        return timer.control | ((timer.control & 1) && now >= timer.compare ? 4u : 0u);
    default: // CVAL
        if (!read) timer.compare = source;
        return timer.compare;
    }
}

u64* StoredRegister(A64::SystemRegisters& sys, u32 encoding) {
    switch (encoding) {
    case Encoding(3, 3, 13, 0, 2): return &sys.tpidr_el0;
    case Encoding(3, 3, 13, 0, 3): return &sys.tpidrro_el0;
    case Encoding(3, 0, 13, 0, 4): return &sys.tpidr_el1;
    case Encoding(3, 0, 12, 0, 0): return &sys.vbar_el1;
    case Encoding(3, 0, 4, 0, 1): return &sys.elr_el1;
    case Encoding(3, 0, 4, 0, 0): return &sys.spsr_el1;
    case Encoding(3, 0, 5, 2, 0): return &sys.esr_el1;
    case Encoding(3, 0, 6, 0, 0): return &sys.far_el1;
    case Encoding(3, 0, 7, 4, 0): return &sys.par_el1;
    case Encoding(3, 0, 2, 0, 0): return &sys.ttbr0_el1;
    case Encoding(3, 0, 2, 0, 1): return &sys.ttbr1_el1;
    case Encoding(3, 0, 2, 0, 2): return &sys.tcr_el1;
    case Encoding(3, 0, 1, 0, 0): return &sys.sctlr_el1;
    case Encoding(3, 0, 10, 2, 0): return &sys.mair_el1;
    case Encoding(3, 0, 0, 0, 5): return &sys.mpidr_el1;
    default: return nullptr;
    }
}
} // namespace

void A64JitState::InvalidateSystemCode(bool lower_ttbr_only, std::optional<u64> page) {
    // VA-keyed blocks may only be reclaimed after leaving generated code.
    if (system->tlb) system->tlb->Select(system->translation_generation, pstate_control);
    if (!lower_ttbr_only) {
        system_flush_pending = CodeFlush::All;
    } else if (system_flush_pending != CodeFlush::All && system_flush_pending != CodeFlush::Lower) {
        if (page && (system_flush_pending != CodeFlush::Page || system_flush_page == *page)) {
            system_flush_pending = CodeFlush::Page;
            system_flush_page = *page;
        } else {
            system_flush_pending = CodeFlush::Lower;
        }
    }
    Atomic::Or(&halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
}

void A64JitState::SystemFetchFault(u64 fault_pc, const A64::UserConfig& config) {
    // A speculative translation or pretranslation can precede demand paging.
    // Unlink all blocks covering the missing instruction before another retry.
    fetch_fault_pc = fault_pc;
    Atomic::Or(&halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
    if (config.callbacks->MemoryReadCode(fault_pc)) {
        pc = fault_pc;
    } else {
        config.callbacks->ExceptionRaised(fault_pc, A64::Exception::NoExecuteFault);
    }
}

void A64JitState::SelectSystemTranslationContext() {
    // Before this EL can dispatch through a linked block, the RSB or the fast
    // dispatch table, unlink lower code compiled under a different root/ASID.
    const auto& root = lower_code_ttbr0[(pstate_control >> 2) & 1];
    if (root && *root != system->ttbr0_el1) {
        ++ttbr0_code_flushes;
        InvalidateSystemCode(true);
    } else if (system->tlb) {
        system->tlb->Select(system->translation_generation, pstate_control);
    }
}

void A64JitState::SetPstate(u32 value) {
    cpsr_nzcv = NZCV::ToX64(value);
    if (!system) return;
    // Re-enter dispatch under the new EL, including when changed by a host
    // callback. Both ELs' translations remain independently addressable.
    if ((value ^ pstate_control) & 4)
        Atomic::Or(&halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
    if ((value ^ pstate_control) & 1) {
        if (pstate_control & 1) {
            system->sp_el1 = sp;
            sp = system->sp_el0;
        } else {
            system->sp_el0 = sp;
            sp = system->sp_el1;
        }
    }
    pstate_control = value & (daif | pan | il | 0xf);
    SelectSystemTranslationContext();
}

void A64JitState::TakeSynchronousException(u64 return_pc, u32 syndrome) {
    const u32 saved = GetPstate();
    const u64 vector = !(saved & 4) ? 0x400 : (saved & 1) ? 0x200 : 0;
    system->spsr_el1 = saved;
    system->elr_el1 = return_pc;
    system->esr_el1 = syndrome;
    const u32 entry_pan = (system->sctlr_el1 & span) ? (saved & pan) : pan;
    SetPstate((saved & nzcv) | entry_pan | daif | el1h);
    pc = system->vbar_el1 + vector;
    exclusive_state = 0;
}

void A64JitState::SystemInstruction(u64 instruction_pc, u32 instruction, const A64::UserConfig& config) {
    pc = instruction_pc + 4;
    const bool privileged = (pstate_control & 4) != 0;
    const auto undefined = [&] { TakeSynchronousException(instruction_pc, esr_il); };
    if ((instruction & 0xffe0001f) == 0xd4000001) { // SVC
        TakeSynchronousException(pc, (0x15u << 26) | esr_il | ((instruction >> 5) & 0xffff));
        return;
    }
    if ((instruction & 0xffe0001f) == 0xd4000002) { // HVC
        if (!privileged) return undefined();
        system->hypercall_imm = static_cast<u16>(instruction >> 5);
        Atomic::Or(&halt_reason, static_cast<u32>(HaltReason::Hypercall));
        return;
    }
    if (instruction == 0xd69f03e0) { // ERET
        if (!privileged) return undefined();
        const u32 saved = static_cast<u32>(system->spsr_el1);
        const u32 mode = saved & 0x1f;
        if (mode != 0 && mode != 4 && mode != el1h) {
            SetPstate((saved & (nzcv | daif)) | (pstate_control & (pan | 0xf)) | il);
        } else {
            SetPstate(saved);
        }
        pc = system->elr_el1;
        exclusive_state = 0;
        return;
    }

    if ((instruction & 0xfff8f01f) == 0xd500401f) { // MSR (immediate)
        const u32 field = ((instruction >> 16) & 7) << 3 | ((instruction >> 5) & 7);
        const u32 imm = (instruction >> 8) & 15;
        const bool user_daif = (field == 30 || field == 31) && (system->sctlr_el1 & (1u << 9));
        if (!privileged && !user_daif) return undefined();
        u32 state = GetPstate();
        switch (field) {
        case 5:  // SPSel
            if (imm > 1) return undefined();
            state = (state & ~1u) | imm;
            break;
        case 4:  // PAN
            if (imm > 1) return undefined();
            state = (state & ~pan) | (imm << 22);
            break;
        case 30: state |= imm << 6; break;    // DAIFSet
        case 31: state &= ~(imm << 6); break; // DAIFClr
        default: return undefined();
        }
        SetPstate(state);
        return;
    }

    const bool read = (instruction & (1u << 21)) != 0;
    const u32 encoding = (instruction >> 5) & 0xffff;
    const u32 rt = instruction & 31;
    const u64 source = rt == 31 ? 0 : reg[rt];
    if ((instruction & 0xfff80000) == 0xd5080000) { // SYS
        if ((instruction & ~0x7fu) == 0xd5087800) { // AT S1E{0,1}{R,W}
            if (!privileged) return undefined();
            auto par = config.callbacks->AddressTranslate(source, (instruction & 0x40) != 0, (instruction & 0x20) != 0);
            if (!par) return undefined();
            system->par_el1 = *par;
            return;
        }
        // VMALLE1, ASIDE1 and the VA / last-level forms, local or inner-shareable.
        if (((instruction >> 12) & 0x7f) == 8) {
            const u32 crm = (instruction >> 8) & 15;
            const u32 op2 = (instruction >> 5) & 7;
            if (!privileged || (crm != 3 && crm != 7) || op2 == 4 || op2 == 6 ||
                (op2 == 0 && rt != 31)) return undefined();
            // VA and last-level variants select a VA in one or all ASIDs.
            // Invalidate across ASIDs, including global mappings.
            // ASIDE1 has no VA; entries for its ASID may be in either half.
            const unsigned t0sz = system->tcr_el1 & 63;
            const unsigned t1sz = (system->tcr_el1 >> 16) & 63;
            constexpr u64 page_mask = (u64{1} << 44) - 1;
            const u64 va_page = source & page_mask;
            const bool va_operand = op2 == 1 || op2 == 5 || ((op2 == 3 || op2 == 7) && (source >> 48) == 0);
            const bool mmu_split = config.system_split_ttbr && (system->sctlr_el1 & 1) && ((system->tcr_el1 >> 59) & 1) == 0;
            const bool canonical_va = va_operand && ((source >> 44) & 15) == 0;
            const bool lower_va = mmu_split && canonical_va &&
                                  (va_page >> 43) == 0 && ((system->tcr_el1 >> 14) & 3) == 0 &&
                                  t0sz >= 16 && t0sz <= 48 &&
                                  va_page < (u64{1} << (64 - t0sz - 12));
            const u64 upper_offset = (~va_page) & page_mask;
            const bool upper_va = mmu_split && canonical_va &&
                                  (va_page >> 43) != 0 && ((system->tcr_el1 >> 30) & 3) == 2 &&
                                  t1sz >= 16 && t1sz <= 48 &&
                                  upper_offset < (u64{1} << (64 - t1sz - 12));
            const u64 upper_page_va = 0xff00000000000000ULL | (va_page << 12);
            const bool lower_asid = op2 == 2 && mmu_split &&
                                    ((system->tcr_el1 >> 14) & 3) == 0 && t0sz >= 16 && t0sz <= 48 &&
                                    config.upper_has_nonglobal &&
                                    !config.upper_has_nonglobal(config.callbacks);
            system->tlbi_lower_va = lower_va || lower_asid;
            system->tlbi_upper_va = upper_va;
            system->tlbi_va = lower_va ? (va_page << 12) : (lower_asid ? ~u64{0} : (upper_va ? upper_page_va : 0));
            if (crm == 3 && config.observe_tlbi_is) {
                config.observe_tlbi_is(config.callbacks, instruction_pc, instruction, source,
                                       ClassifyTlbiForTrace(op2, source, lower_va, *system, config.system_split_ttbr));
            }
            const bool upper_no_exec = upper_va && config.upper_exec_covers_page &&
                !config.upper_exec_covers_page(config.callbacks, upper_page_va);
            const bool upper_precise_tlb = upper_no_exec && config.invalidate_upper_tlb_page &&
                config.invalidate_upper_tlb_page(config.callbacks, upper_page_va);
            const bool lower_precise_tlb = lower_va && config.invalidate_lower_tlb_page &&
                config.invalidate_lower_tlb_page(config.callbacks, system->tlbi_va);
            if (!upper_precise_tlb) {
                if (!lower_precise_tlb) ++system->translation_generation;
                if (upper_no_exec) {
                    if (system->tlb) system->tlb->Select(system->translation_generation, pstate_control);
                } else {
                    const bool precise = lower_va && config.system_precise_lower_tlbi &&
                                         !system->lower_fetch_may_span_pages;
                    InvalidateSystemCode(lower_va || lower_asid,
                                         precise ? std::optional{system->tlbi_va} : std::nullopt);
                    if (config.system_precise_lower_tlbi && system->lower_fetch_may_span_pages)
                        tlbi_retires_lower_fetch = true;
                }
            }
            if (config.hook_tlbi) {
                const auto scope = crm == 3 ? HaltReason::InnerShareableTLBI : HaltReason::LocalTLBI;
                Atomic::Or(&halt_reason, static_cast<u32>(scope));
            }
            return;
        }
        if ((instruction & ~31u) == 0xd50b7420) { // DC ZVA
            if ((config.dczid_el0 & 16) || (!privileged && !(system->sctlr_el1 & (1u << 14))))
                return undefined();
            const u64 bytes = 4ULL << (config.dczid_el0 & 15);
            const u64 base = source & ~(bytes - 1);
            if (system->tlb && bytes <= 4096) {
                // The block lies within one page: zero it through a write
                // TLB hit, exactly where generated stores would land.
                const auto& view = system->tlb->active[static_cast<size_t>(A64::MemoryPermission::Write)];
                const auto& entry = view.entries[(base >> 12) & (A64::SystemTlb::sets - 1)];
                if (entry.tag == ((base & ~u64{4095}) | view.context)) {
                    std::memset(reinterpret_cast<u8*>(entry.addend + base), 0, bytes);
                    return;
                }
            }
            for (u64 offset = 0; offset < bytes; offset += 4) {
                config.callbacks->MemoryWrite32(base + offset, 0);
                if (system->data_abort) {
                    pc = instruction_pc;
                    break;
                }
            }
            return;
        }
        const bool by_va = (instruction & ~31u) == 0xd50b7520; // IC IVAU
        const bool ialluis = instruction == 0xd508711f;
        if (by_va || instruction == 0xd508751f || ialluis) {
            if (!privileged && !(by_va && (system->sctlr_el1 & (1u << 26)))) return undefined();
            system->ic_physical_line.reset();
            if (by_va && config.resolve_ic) {
                u64 pa;
                if (const auto esr = config.resolve_ic(config.callbacks, source, &pa)) {
                    system->far_el1 = source;
                    TakeSynchronousException(instruction_pc, esr | (1u << 8)); // CM
                } else {
                    const u64 bytes = u64{4} << (config.ctr_el0 & 15);
                    system->ic_physical_line = pa & ~(bytes - 1);
                    Atomic::Or(&halt_reason, static_cast<u32>(HaltReason::InnerShareableIC));
                }
                return;
            }
            InvalidateSystemCode();
            if (ialluis && config.hook_ic_ialluis)
                Atomic::Or(&halt_reason, static_cast<u32>(HaltReason::InnerShareableIC));
            return;
        }
        return undefined();
    }
    // The EL0 counter views share the host timebase; CNTKCTL_EL1 controls
    // physical and virtual access independently. CNTFRQ is visible with either.
    const u32 op2 = encoding & 7;
    const u32 crm = (encoding >> 3) & 15;
    const bool timer = (encoding & ~15u) == Encoding(3, 3, 14, 2, 0) && op2 <= 2;
    const u32 allow = timer ? (crm == 2 ? 1u << 9 : 1u << 8) : CounterReadEnableMask(encoding);
    if (timer || (read && allow != 0)) {
        if (!privileged && !(system->cntkctl_el1 & allow)) {
            // ISS for a trapped timer MRS/MSR: Op0, Op2, Op1, CRn, Rt, CRm, direction.
            const u32 iss = (3u << 20) | (op2 << 17) | (3u << 14) | (14u << 10) |
                            (rt << 5) | (crm << 1) | u32(read);
            TakeSynchronousException(instruction_pc, (0x18u << 26) | esr_il | iss);
            return;
        }
        u64 value;
        if (timer) {
            auto& state = crm == 2 ? system->physical_timer : system->virtual_timer;
            value = AccessTimer(state, op2, read, source, config.callbacks->GetCNTPCT());
        } else {
            value = op2 == 0 ? config.cntfrq_el0 : config.callbacks->GetCNTPCT();
        }
        if (read && rt != 31) reg[rt] = value;
        return;
    }
    if (encoding == Encoding(3, 6, 15, 1, 5) && config.aprr_changed) {
        const u64 old = system->aprr_el0;
        if (read) {
            if (rt != 31) reg[rt] = old;
        } else {
            // Only the unguarded JIT permission field is writable at EL0.
            constexpr u64 mask = u64{3} << 20;
            system->aprr_el0 = privileged ? source : ((old & ~mask) | (source & mask));
            if (((old ^ system->aprr_el0) & (u64{15} << 20)) != 0)
                config.aprr_changed(config.callbacks);
        }
        return;
    }
    const bool user_access = (encoding == Encoding(3, 3, 4, 2, 1) && (system->sctlr_el1 & (1u << 9))) ||
                             encoding == Encoding(3, 3, 13, 0, 2) ||
                             (read && encoding == Encoding(3, 3, 13, 0, 3));
    if (!privileged && !user_access) return undefined();
    u64 result = 0;
    // The AArch64 feature ID registers are read-only at EL1. Kernels query
    // whole groups, including ID registers for optional extensions they lack.
    if ((encoding & ~31u) == Encoding(3, 0, 0, 4, 0)) {
        if (!read) return undefined();
        switch (encoding) {
        case Encoding(3, 0, 0, 4, 0): // ID_AA64PFR0_EL1: AArch64 EL0/1 with FP and AdvSIMD
            result = 0x11;
            break;
        case Encoding(3, 0, 0, 6, 0): // ID_AA64ISAR0_EL1: AES/PMULL, SHA1, SHA256, CRC32
            result = (2u << 4) | (1u << 8) | (1u << 12) | (1u << 16);
            break;
        case Encoding(3, 0, 0, 6, 1): // ID_AA64ISAR1_EL1: implementation-defined PAuth
            result = pauth ? ((5u << 8) | (1u << 28)) : 0;
            break;
        case Encoding(3, 0, 0, 7, 0): // ID_AA64MMFR0_EL1
            result = config.id_aa64mmfr0_el1;
            break;
        case Encoding(3, 0, 0, 7, 1): // ID_AA64MMFR1_EL1: FEAT_PAN
            result = 1u << 20;
            break;
        case Encoding(3, 0, 0, 4, 1): // ID_AA64PFR1_EL1
        case Encoding(3, 0, 0, 4, 2): // ID_AA64PFR2_EL1
        case Encoding(3, 0, 0, 4, 4): // ID_AA64ZFR0_EL1
        case Encoding(3, 0, 0, 5, 0): // ID_AA64DFR0_EL1
        case Encoding(3, 0, 0, 6, 2): // ID_AA64ISAR2_EL1
        case Encoding(3, 0, 0, 7, 2): // ID_AA64MMFR2_EL1
            break;
        default: return undefined();
        }
        if (rt != 31) reg[rt] = result;
        return;
    }
    switch (encoding) {
    case Encoding(3, 0, 0, 0, 0): // MIDR_EL1
        if (!read) return undefined();
        result = config.midr_el1;
        break;
    case Encoding(3, 2, 0, 0, 0): // CSSELR_EL1
        result = system->csselr_el1;
        if (!read) system->csselr_el1 = static_cast<u32>(source) & 15;
        break;
    case Encoding(3, 1, 0, 0, 0): // CCSIDR_EL1
        if (!read) return undefined();
        result = config.ccsidr_el1[system->csselr_el1 & 15];
        break;
    case Encoding(3, 1, 0, 0, 1): // CLIDR_EL1
        if (!read) return undefined();
        result = config.clidr_el1;
        break;
    case Encoding(3, 0, 13, 0, 1): // CONTEXTIDR_EL1: trace context, independent of the TTBR ASID.
        result = system->contextidr_el1;
        if (!read) system->contextidr_el1 = static_cast<u32>(source);
        break;
    case Encoding(3, 0, 12, 1, 0): // ISR_EL1
        if (!read) return undefined();
        result = system->interrupt_status & 0x1c0u;
        break;
    case Encoding(3, 0, 14, 1, 0): // CNTKCTL_EL1
        result = system->cntkctl_el1;
        if (!read) system->cntkctl_el1 = static_cast<u32>(source) & 0x203ffu; // EVNTIS and bits [9:0]
        break;
    case Encoding(3, 0, 4, 2, 2): // CurrentEL
        if (!read) return undefined();
        result = pstate_control & 0xc;
        break;
    case Encoding(3, 0, 4, 2, 0): // SPSel
    case Encoding(3, 0, 4, 2, 3): // PAN
    case Encoding(3, 3, 4, 2, 1): { // DAIF
        const u32 mask = encoding == Encoding(3, 0, 4, 2, 0) ? 1 :
                         encoding == Encoding(3, 0, 4, 2, 3) ? pan : daif;
        result = pstate_control & mask;
        if (!read) SetPstate((GetPstate() & ~mask) | (static_cast<u32>(source) & mask));
        break;
    }
    case Encoding(3, 0, 4, 1, 0): // SP_EL0
        if (!(pstate_control & 1)) return undefined();
        result = system->sp_el0;
        if (!read) system->sp_el0 = source;
        break;
    default: {
        auto* slot = StoredRegister(*system, encoding);
        if (!slot || (!read && slot == &system->mpidr_el1)) return undefined();
        result = *slot;
        if (!read) {
            *slot = slot == &system->vbar_el1 ? source & ~u64{0x7ff} : source;
            if (pauth && slot == &system->sctlr_el1) pauth->sctlr = source;
            constexpr u64 pauth_enables = (u64{1} << 31) | (u64{1} << 30) | (u64{1} << 27) | (u64{1} << 13);
            const bool pauth_only = slot == &system->sctlr_el1 && config.system_split_ttbr &&
                                    ((result ^ *slot) & ~pauth_enables) == 0;
            if (result != *slot && !pauth_only && (slot == &system->sctlr_el1 || slot == &system->tcr_el1 ||
                slot == &system->ttbr0_el1 || slot == &system->ttbr1_el1 || slot == &system->mair_el1)) {
                ++system->translation_generation;
                const bool lower = config.system_split_ttbr && slot == &system->ttbr0_el1;
                if (lower && config.system_track_lower_ttbr0) {
                    ++ttbr0_writes;
                    SelectSystemTranslationContext();
                } else {
                    InvalidateSystemCode(lower);
                }
            }
        }
    }
    }
    if (read && rt != 31) reg[rt] = result;
}
} // namespace Dynarmic::Backend::X64
