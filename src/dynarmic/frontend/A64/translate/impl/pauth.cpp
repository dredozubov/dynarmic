// SPDX-License-Identifier: 0BSD
#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

// PAuth IR operations 0..3 sign (IA/IB/DA/DB), 4..7 authenticate,
// 8 computes PACGA, and 9/10 strip instruction/data PAC fields.
bool TranslatorVisitor::PAC_reg(bool zero, bool auth, Imm<2> key, Reg rn, Reg rd) {
    if (!options.pauth) return InterpretThisInstruction();
    if (zero && rn != Reg::ZR) return UnallocatedEncoding();
    const auto modifier = zero ? ir.Imm64(0) : rn == Reg::SP ? ir.GetSP() : ir.GetX(rn);
    ir.SetX(rd, ir.PAuth(ir.GetX(rd), modifier, key.ZeroExtend<u8>() + (auth ? 4 : 0)));
    return true;
}

bool TranslatorVisitor::XPAC_1(bool data, Reg rd) {
    if (!options.pauth) return InterpretThisInstruction();
    ir.SetX(rd, ir.PAuth(ir.GetX(rd), ir.Imm64(0), data ? 10 : 9));
    return true;
}

bool TranslatorVisitor::PACGA(Reg rm, Reg rn, Reg rd) {
    if (!options.pauth) return InterpretThisInstruction();
    ir.SetX(rd, ir.PAuth(ir.GetX(rn), rm == Reg::SP ? ir.GetSP() : ir.GetX(rm), 8));
    return true;
}

bool TranslatorVisitor::PAuthBranch(bool modifier_reg, bool key_b, Reg rn, Reg rm, bool link) {
    if (!options.pauth) return InterpretThisInstruction();
    if (!modifier_reg && rm != Reg::ZR) return UnallocatedEncoding();
    const auto modifier = !modifier_reg ? ir.Imm64(0) : rm == Reg::SP ? ir.GetSP() : ir.GetX(rm);
    const auto target = ir.PAuth(ir.GetX(rn), modifier, key_b ? 5 : 4);
    if (link) {
        ir.SetX(Reg::LR, ir.Imm64(ir.PC() + 4));
        ir.PushRSB(ir.current_location->AdvancePC(4));
    }
    ir.SetPC(target);
    ir.SetTerm(IR::Term::FastDispatchHint{});
    return false;
}

bool TranslatorVisitor::BRA(bool z, bool m, Reg rn, Reg rm) {
    return PAuthBranch(z, m, rn, rm, false);
}

bool TranslatorVisitor::BLRA(bool z, bool m, Reg rn, Reg rm) {
    return PAuthBranch(z, m, rn, rm, true);
}

bool TranslatorVisitor::RETA(bool key_b) {
    if (!options.pauth) return InterpretThisInstruction();
    ir.SetPC(ir.PAuth(ir.GetX(Reg::LR), ir.GetSP(), key_b ? 5 : 4));
    ir.SetTerm(IR::Term::PopRSBHint{});
    return false;
}

bool TranslatorVisitor::LDRA(bool key_b, bool sign, Imm<9> imm9, bool writeback, Reg rn, Reg rt) {
    if (!options.pauth) return InterpretThisInstruction();
    if (writeback && rn == rt && rn != Reg::SP) return UnpredictableInstruction();
    const auto base = rn == Reg::SP ? ir.GetSP() : ir.GetX(rn);
    const auto offset = concatenate(Imm<1>{sign}, imm9, Imm<3>{0}).SignExtend<s64>();
    const IR::U64 addr = ir.Add(ir.PAuth(base, ir.Imm64(0), key_b ? 7 : 6), ir.Imm64(offset));
    ir.SetX(rt, Mem(addr, 8, IR::AccType::NORMAL));
    if (writeback) {
        if (rn == Reg::SP) ir.SetSP(addr);
        else ir.SetX(rn, addr);
    }
    return true;
}

}  // namespace Dynarmic::A64
