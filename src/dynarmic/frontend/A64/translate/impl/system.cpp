/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// Register encodings used by MRS and MSR.
// Order of fields: op0, CRn, op1, op2, CRm.
enum class SystemRegisterEncoding : u32 {
    ID_AA64ISAR1_EL1 = 0b11'0000'000'001'0110,
    // Counter-timer Frequency register
    CNTFRQ_EL0 = 0b11'1110'011'000'0000,
    // Counter-timer Physical Count register
    CNTPCT_EL0 = 0b11'1110'011'001'0000,
    // x86Sim: Counter-timer Virtual Count register (CNTVOFF is 0 for user code on Apple platforms: same as CNTPCT),
    // and the self-synchronized views (FEAT_ECV): JavaScriptCore's WTF::UnbarrieredMonotonicTime reads CNTVCT_EL0
    CNTVCT_EL0 = 0b11'1110'011'010'0000,
    CNTPCTSS_EL0 = 0b11'1110'011'101'0000,
    CNTVCTSS_EL0 = 0b11'1110'011'110'0000,
    // Cache Type Register
    CTR_EL0 = 0b11'0000'011'001'0000,
    // Data Cache Zero ID register
    DCZID_EL0 = 0b11'0000'011'111'0000,
    // Floating-point Control Register
    FPCR = 0b11'0100'011'000'0100,
    // Floating-point Status Register
    FPSR = 0b11'0100'011'001'0100,
    // NZCV, Condition Flags
    NZCV = 0b11'0100'011'000'0010,
    // Read/Write Software Thread ID Register
    TPIDR_EL0 = 0b11'1101'011'010'0000,
    // Read-Only Software Thread ID Register
    TPIDRRO_EL0 = 0b11'1101'011'011'0000,
};

bool TranslatorVisitor::HINT(Imm<4> CRm, Imm<3> op2) {
    if (!options.pauth) return true;
    const u8 hint = concatenate(CRm, op2).ZeroExtend<u8>();
    if (hint == 7) return XPAC_1(false, Reg::LR);
    if (hint >= 8 && hint <= 14 && (hint & 1) == 0) {
        // PACIA1716, PACIB1716, AUTIA1716, AUTIB1716.
        const u8 op = ((hint >> 1) & 1) | (hint & 4);
        ir.SetX(Reg::R17, ir.PAuth(ir.GetX(Reg::R17), ir.GetX(Reg::R16), op));
    }
    if (hint >= 24 && hint <= 31) {
        const u8 op = ((hint >> 1) & 1) | (hint & 4);
        ir.SetX(Reg::LR, ir.PAuth(ir.GetX(Reg::LR), (hint & 1) ? ir.GetSP() : ir.Imm64(0), op));
    }
    return true;
}

bool TranslatorVisitor::NOP() {
    return true;
}

bool TranslatorVisitor::YIELD() {
    if (!options.hook_hint_instructions) {
        return true;
    }
    return RaiseException(Exception::Yield);
}

bool TranslatorVisitor::WFE() {
    if (!options.hook_hint_instructions) {
        return true;
    }
    return RaiseException(Exception::WaitForEvent);
}

bool TranslatorVisitor::WFI() {
    if (!options.hook_hint_instructions) {
        return true;
    }
    return RaiseException(Exception::WaitForInterrupt);
}

bool TranslatorVisitor::SEV() {
    if (!options.hook_hint_instructions) {
        return true;
    }
    return RaiseException(Exception::SendEvent);
}

bool TranslatorVisitor::SEVL() {
    if (!options.hook_hint_instructions) {
        return true;
    }
    return RaiseException(Exception::SendEventLocal);
}

bool TranslatorVisitor::CLREX(Imm<4> /*CRm*/) {
    ir.ClearExclusive();
    return true;
}

bool TranslatorVisitor::DSB(Imm<4> /*CRm*/) {
    ir.DataSynchronizationBarrier();
    return true;
}

bool TranslatorVisitor::DMB(Imm<4> /*CRm*/) {
    ir.DataMemoryBarrier();
    return true;
}

bool TranslatorVisitor::ISB(Imm<4> /*CRm*/) {
    ir.InstructionSynchronizationBarrier();
    ir.SetPC(ir.Imm64(ir.current_location->PC() + 4));
    ir.SetTerm(IR::Term::ReturnToDispatch{});
    return false;
}

bool TranslatorVisitor::SB() {
    return true;
}

bool TranslatorVisitor::SystemInstruction(u32 instruction) {
    ir.SystemInstruction(instruction);
    ir.SetTerm(IR::Term::CheckHalt{IR::Term::ReturnToDispatch{}});
    return false;
}

bool TranslatorVisitor::SYS(Imm<3> op1, Imm<4> CRn, Imm<4> CRm, Imm<3> op2, Reg Rt) {
    if (!options.system) return InterpretThisInstruction();
    const u32 fields = concatenate(op1, CRn, CRm, op2).ZeroExtend<u32>();
    return SystemInstruction(0xd5080000 | (fields << 5) | static_cast<u32>(Rt));
}

bool TranslatorVisitor::ERET() {
    return options.system ? SystemInstruction(0xd69f03e0) : InterpretThisInstruction();
}

bool TranslatorVisitor::MSR_imm(Imm<3> op1, Imm<4> CRm, Imm<3> op2) {
    if (!options.system) return InterpretThisInstruction();
    return SystemInstruction(0xd500401f | (op1.ZeroExtend() << 16) |
                             (CRm.ZeroExtend() << 8) | (op2.ZeroExtend() << 5));
}

bool TranslatorVisitor::MSR_reg(Imm<1> o0, Imm<3> op1, Imm<4> CRn, Imm<4> CRm, Imm<3> op2, Reg Rt) {
    const auto sys_reg = concatenate(Imm<1>{1}, o0, CRn, op1, op2, CRm).ZeroExtend<SystemRegisterEncoding>();
    if (options.system && sys_reg != SystemRegisterEncoding::NZCV &&
        sys_reg != SystemRegisterEncoding::FPCR && sys_reg != SystemRegisterEncoding::FPSR) {
        return SystemInstruction(0xd5100000 | concatenate(o0, op1, CRn, CRm, op2).ZeroExtend<u32>() << 5 |
                                 static_cast<u32>(Rt));
    }
    switch (sys_reg) {
    case SystemRegisterEncoding::FPCR:
        ir.SetFPCR(X(32, Rt));
        ir.SetPC(ir.Imm64(ir.current_location->PC() + 4));
        ir.SetTerm(IR::Term::FastDispatchHint{});
        return false;
    case SystemRegisterEncoding::FPSR:
        ir.SetFPSR(X(32, Rt));
        return true;
    case SystemRegisterEncoding::NZCV:
        ir.SetNZCVRaw(X(32, Rt));
        return true;
    case SystemRegisterEncoding::TPIDR_EL0:
        ir.SetTPIDR(X(64, Rt));
        return true;
    default:
        break;
    }
    return InterpretThisInstruction();
}

bool TranslatorVisitor::MRS(Imm<1> o0, Imm<3> op1, Imm<4> CRn, Imm<4> CRm, Imm<3> op2, Reg Rt) {
    const auto sys_reg = concatenate(Imm<1>{1}, o0, CRn, op1, op2, CRm).ZeroExtend<SystemRegisterEncoding>();
    const auto system_read = [&] {
        return SystemInstruction(0xd5300000 | concatenate(o0, op1, CRn, CRm, op2).ZeroExtend<u32>() << 5 |
                                 static_cast<u32>(Rt));
    };
    switch (sys_reg) {
    case SystemRegisterEncoding::ID_AA64ISAR1_EL1:
        if (options.system) return system_read();
        if (!options.pauth) return InterpretThisInstruction();
        // API=5 (IMPDEF with FPACCOMBINE), GPI=1.
        X(64, Rt, ir.Imm64((5ULL << 8) | (1ULL << 28)));
        return true;
    case SystemRegisterEncoding::CNTFRQ_EL0:
        if (options.system) return system_read();
        X(32, Rt, ir.GetCNTFRQ());
        return true;
    case SystemRegisterEncoding::CNTPCT_EL0:
    case SystemRegisterEncoding::CNTVCT_EL0:
    case SystemRegisterEncoding::CNTPCTSS_EL0:
    case SystemRegisterEncoding::CNTVCTSS_EL0:
        // HACK: Ensure that this is the first instruction in the block it's emitted in, so the cycle count is most up-to-date.
        if (!ir.block.empty() && !options.wall_clock_cntpct) {
            ir.block.CycleCount()--;
            ir.SetTerm(IR::Term::LinkBlock{*ir.current_location});
            return false;
        }
        if (options.system) return system_read();
        X(64, Rt, ir.GetCNTPCT());
        return true;
    case SystemRegisterEncoding::CTR_EL0:
        X(32, Rt, ir.GetCTR());
        return true;
    case SystemRegisterEncoding::DCZID_EL0:
        X(32, Rt, ir.GetDCZID());
        return true;
    case SystemRegisterEncoding::FPCR:
        X(32, Rt, ir.GetFPCR());
        return true;
    case SystemRegisterEncoding::FPSR:
        X(32, Rt, ir.GetFPSR());
        return true;
    case SystemRegisterEncoding::NZCV:
        X(32, Rt, ir.GetNZCVRaw());
        return true;
    case SystemRegisterEncoding::TPIDR_EL0:
        if (options.system) return system_read();
        X(64, Rt, ir.GetTPIDR());
        return true;
    case SystemRegisterEncoding::TPIDRRO_EL0:
        if (options.system) return system_read();
        X(64, Rt, ir.GetTPIDRRO());
        return true;
    }
    return options.system ? system_read() : InterpretThisInstruction();
}

}  // namespace Dynarmic::A64
