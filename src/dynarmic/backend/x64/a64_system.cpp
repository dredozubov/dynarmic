// SPDX-License-Identifier: 0BSD
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/interface/A64/config.h"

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

void A64JitState::SetPstate(u32 value) {
    cpsr_nzcv = NZCV::ToX64(value);
    if (!system) return;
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

void A64JitState::SystemInstruction(u64 instruction_pc, u32 instruction) {
    pc = instruction_pc + 4;
    const bool privileged = (pstate_control & 4) != 0;
    const auto undefined = [&] { TakeSynchronousException(instruction_pc, esr_il); };
    if ((instruction & 0xffe0001f) == 0xd4000001) { // SVC
        TakeSynchronousException(pc, (0x15u << 26) | esr_il | ((instruction >> 5) & 0xffff));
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
        if (!privileged) return undefined();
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
    const bool user_access = encoding == Encoding(3, 3, 13, 0, 2) ||
                             (read && encoding == Encoding(3, 3, 13, 0, 3));
    if (!privileged && !user_access) return undefined();
    u64 result = 0;
    switch (encoding) {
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
        }
    }
    }
    if (read && rt != 31) reg[rt] = result;
}
} // namespace Dynarmic::Backend::X64
