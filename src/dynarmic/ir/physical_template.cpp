// SPDX-License-Identifier: 0BSD
#include "dynarmic/ir/physical_template.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <unordered_map>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::IR {
namespace {
constexpr u32 version = 3;
constexpr size_t max_ops = 8192;
enum class Arg : u8 { Ref,
                      Empty,
                      Flag,
                      Byte,
                      Half,
                      Word,
                      Long,
                      Reg,
                      Vec,
                      Cond,
                      Access,
                      NZCV };
enum class End : u8 { Return,
                      Link,
                      FastLink,
                      Pop,
                      Dispatch,
                      If,
                      Bit,
                      Halt };

struct Writer {
    std::vector<u8> out;
    template<typename T>
    void word(T v) {
        for (size_t i = 0; i < sizeof(T); ++i)
            out.push_back(u8(v >> (i * 8)));
    }
    template<typename Tag>
    void tag(Tag k) { word(u8(k)); }
};

struct Reader {
    std::span<const u8> rest;
    bool ok = true;
    template<typename T>
    T word() {
        if (rest.size() < sizeof(T)) {
            ok = false;
            return {};
        }
        T result{};
        if constexpr (std::endian::native == std::endian::little) {
            std::memcpy(&result, rest.data(), sizeof(result));
        } else {
            for (size_t i = 0; i < sizeof(T); ++i)
                result |= T(rest[i]) << (i * 8);
        }
        rest = rest.subspan(sizeof(T));
        return result;
    }
};

// Only these instruction forms have a VA-independent IR body. B/B.cond
// retain their PC dependency exclusively in LinkBlock terminal descriptors.
// Other forms, including ADR(P), BL, literal loads, faults and HVC, keep
// their original virtual address as an additional guard.
bool relocatable(std::span<const u8> instructions) {
    for (size_t i = 0; i < instructions.size(); i += 4) {
        u32 op;
        std::memcpy(&op, instructions.data() + i, sizeof(op));
        const bool add_sub_imm = (op & 0x1f800000) == 0x11000000;
        const bool movz64 = (op & 0xff800000) == 0xd2800000;
        const bool b = (op & 0xfc000000) == 0x14000000;
        const bool bcond = (op & 0xff000010) == 0x54000000;
        const bool br_ret = (op & 0xfffffc1f) == 0xd61f0000 || (op & 0xfffffc1f) == 0xd65f0000;
        if (!(add_sub_imm || movz64 || b || bcond || br_ret || op == 0xd503201f))
            return false;
    }
    return true;
}

bool encode_end(Writer& w, const Terminal& t) {
    if (boost::get<Term::ReturnToDispatch>(&t))
        w.tag(End::Return);
    else if (const auto* v = boost::get<Term::LinkBlock>(&t)) {
        w.tag(End::Link);
        w.word(v->next.Value());
    } else if (const auto* v = boost::get<Term::LinkBlockFast>(&t)) {
        w.tag(End::FastLink);
        w.word(v->next.Value());
    } else if (boost::get<Term::PopRSBHint>(&t))
        w.tag(End::Pop);
    else if (boost::get<Term::FastDispatchHint>(&t))
        w.tag(End::Dispatch);
    else if (const auto* v = boost::get<Term::If>(&t)) {
        w.tag(End::If);
        w.tag(v->if_);
        return encode_end(w, v->then_) && encode_end(w, v->else_);
    } else if (const auto* v = boost::get<Term::CheckBit>(&t)) {
        w.tag(End::Bit);
        return encode_end(w, v->then_) && encode_end(w, v->else_);
    } else if (const auto* v = boost::get<Term::CheckHalt>(&t)) {
        w.tag(End::Halt);
        return encode_end(w, v->else_);
    } else
        return false;  // Interpret can depend on instructions fetched by a later optimization.
    return true;
}

std::optional<Terminal> decode_end(Reader& r, u64 delta, size_t depth = 0) {
    if (depth >= 8 || !r.ok)
        return {};
    const auto tag = End(r.word<u8>());
    const auto read_target = [&] {
        const A64::LocationDescriptor target{LocationDescriptor{r.word<u64>()}};
        return target.SetPC(target.PC() + delta);
    };
    switch (tag) {
    case End::Return:
        return Term::ReturnToDispatch{};
    case End::Pop:
        return Term::PopRSBHint{};
    case End::Dispatch:
        return Term::FastDispatchHint{};
    case End::Link:
        return Term::LinkBlock{read_target()};
    case End::FastLink:
        return Term::LinkBlockFast{read_target()};
    case End::Halt: {
        auto child = decode_end(r, delta, depth + 1);
        if (child)
            return Term::CheckHalt{std::move(*child)};
        break;
    }
    case End::Bit:
    case End::If: {
        const auto cond = tag == End::If ? Cond(r.word<u8>()) : Cond::AL;
        if (cond > Cond::NV)
            return {};
        auto yes = decode_end(r, delta, depth + 1);
        auto no = decode_end(r, delta, depth + 1);
        if (!yes || !no)
            return {};
        if (tag == End::If)
            return Term::If{cond, std::move(*yes), std::move(*no)};
        return Term::CheckBit{std::move(*yes), std::move(*no)};
    }
    }
    return {};
}

bool allowed(Opcode op) {
    if (size_t(op) >= OpcodeCount)
        return false;
    switch (op) {
    case Opcode::CallHostFunction:  // embeds a native function address
    case Opcode::Identity:
#define OPCODE(...)
#define A64OPC(...)
#define A32OPC(name, ...) case Opcode::A32##name:
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A64OPC
#undef A32OPC
        return false;
    default:
        return true;
    }
}

bool encode_arg(Writer& w, Value v, const std::unordered_map<const Inst*, u16>& indices) {
    if (!v.IsImmediate()) {
        const auto it = indices.find(v.GetInst());
        if (it == indices.end())
            return false;
        w.tag(Arg::Ref);
        w.word(it->second);
        return true;
    }
    switch (v.GetType()) {
    case Type::Void:
        w.tag(Arg::Empty);
        break;
    case Type::U1:
        w.tag(Arg::Flag);
        w.word(u8(v.GetU1()));
        break;
    case Type::U8:
        w.tag(Arg::Byte);
        w.word(v.GetU8());
        break;
    case Type::U16:
        w.tag(Arg::Half);
        w.word(v.GetU16());
        break;
    case Type::U32:
        w.tag(Arg::Word);
        w.word(v.GetU32());
        break;
    case Type::U64:
        w.tag(Arg::Long);
        w.word(v.GetU64());
        break;
    case Type::A64Reg:
        w.tag(Arg::Reg);
        w.tag(v.GetA64RegRef());
        break;
    case Type::A64Vec:
        w.tag(Arg::Vec);
        w.tag(v.GetA64VecRef());
        break;
    case Type::Cond:
        w.tag(Arg::Cond);
        w.tag(v.GetCond());
        break;
    case Type::AccType:
        w.tag(Arg::Access);
        w.tag(v.GetAccType());
        break;
    case Type::NZCVFlags:
        w.tag(Arg::NZCV);
        break;
    default:
        return false;
    }
    return true;
}

std::optional<Value> decode_arg(Reader& r, const std::vector<Inst*>& previous) {
    switch (Arg(r.word<u8>())) {
    case Arg::Ref: {
        auto i = r.word<u16>();
        if (i < previous.size())
            return Value(previous[i]);
        break;
    }
    case Arg::Empty:
        return Value{};
    case Arg::Flag: {
        const auto v = r.word<u8>();
        if (v < 2)
            return Value(bool(v));
        break;
    }
    case Arg::Byte:
        return Value(r.word<u8>());
    case Arg::Half:
        return Value(r.word<u16>());
    case Arg::Word:
        return Value(r.word<u32>());
    case Arg::Long:
        return Value(r.word<u64>());
    case Arg::Reg: {
        const auto v = r.word<u8>();
        if (v <= 31)
            return Value(A64::Reg(v));
        break;
    }
    case Arg::Vec: {
        const auto v = r.word<u8>();
        if (v <= 31)
            return Value(A64::Vec(v));
        break;
    }
    case Arg::Cond: {
        const auto v = r.word<u8>();
        if (v <= u8(Cond::NV))
            return Value(Cond(v));
        break;
    }
    case Arg::Access: {
        const auto v = r.word<u8>();
        if (v <= u8(AccType::GPR_PAIR64))
            return Value(AccType(v));
        break;
    }
    case Arg::NZCV:
        return Value::EmptyNZCVImmediateMarker();
    }
    return {};
}
}  // namespace

std::vector<u8> EncodePhysicalTemplate(const Block& block, std::span<const u8> instructions, u64 options) {
    if (block.HasConditionFailedLocation() || block.GetCondition() != Cond::AL || instructions.empty() || instructions.size() > 4096 || instructions.size() % 4 || block.CycleCount() != instructions.size() / 4 || block.size() > max_ops)
        return {};
    Writer w;
    w.out.reserve(instructions.size() + block.size() * 12 + 64);
    w.word(version);
    w.word(options);
    w.word(block.Location().Value());
    w.word(u8(relocatable(instructions)));
    w.word(u16(instructions.size()));
    w.out.insert(w.out.end(), instructions.begin(), instructions.end());
    w.word(u16(block.size()));
    if (!encode_end(w, block.GetTerminal()))
        return {};
    std::unordered_map<const Inst*, u16> indices;
    indices.reserve(block.size());
    for (const auto& op : block) {
        if (!allowed(op.GetOpcode()) || op.GetName() > std::numeric_limits<u16>::max())
            return {};
        w.word(u16(op.GetOpcode()));
        w.word(u16(op.GetName()));
        for (size_t i = 0; i < op.NumArgs(); ++i) {
            if (!encode_arg(w, op.GetArg(i), indices))
                return {};
        }
        indices.emplace(&op, u16(indices.size()));
    }
    return std::move(w.out);
}

std::optional<Block> DecodePhysicalTemplate(LocationDescriptor location, std::span<const u8> code, std::span<const u8> record, u64 options, std::vector<Inst*>& previous, size_t& source_bytes) {
    source_bytes = 0;
    Reader r{record};
    if (r.word<u32>() != version || r.word<u64>() != options)
        return {};
    const A64::LocationDescriptor original{LocationDescriptor{r.word<u64>()}};
    const A64::LocationDescriptor current{location};
    const auto can_rebase = r.word<u8>();
    if (can_rebase > 1 || original.SetPC(0) != current.SetPC(0) ||
        ((original.PC() ^ current.PC()) & 4095) || (!can_rebase && original != current))
        return {};
    const auto length = r.word<u16>();
    const auto available = std::min<size_t>(length, code.size());
    if (length == 0 || length % 4 || length > r.rest.size() ||
        !std::equal(r.rest.begin(), r.rest.begin() + available, code.begin()))
        return {};
    source_bytes = length;
    if (length > code.size()) return {};
    if (original != current && !relocatable(code.first(length)))
        return {};
    r.rest = r.rest.subspan(length);
    const auto count = r.word<u16>();
    if (count > max_ops || size_t(count) * 4 > r.rest.size())
        return {};
    auto terminal = decode_end(r, current.PC() - original.PC());
    if (!r.ok || !terminal)
        return {};
    Block block{location};
    block.SetTerminal(std::move(*terminal));
    block.CycleCount() = length / 4;
    block.SetEndLocation(A64::LocationDescriptor(location).AdvancePC(length));
    previous.clear();
    previous.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto op = Opcode(r.word<u16>());
        const auto name = r.word<u16>();
        if (!r.ok || !allowed(op))
            return {};
        std::array<Value, max_arg_count> args{};
        const size_t nargs = GetNumArgsOf(op);
        for (size_t n = 0; n < nargs; ++n) {
            auto arg = decode_arg(r, previous);
            if (!r.ok || !arg || !AreTypesCompatible(arg->GetType(), GetArgTypeOf(op, n)))
                return {};
            if (arg->GetType() == Type::AccType) {
                if (!arg->IsImmediate()) return {};
                if (arg->GetAccType() == AccType::GPR_PAIR64 &&
                    (!(options & (u64{1} << 13)) || (op != Opcode::A64ReadMemory128 && op != Opcode::A64WriteMemory128)))
                    return {};
            }
            if (op == Opcode::GetNZCVFromOp && (arg->IsImmediate() || !arg->GetInst()->MayGetNZCVFromOp()))
                return {};
            args[n] = *arg;
        }
        switch (nargs) {
        case 0:
            block.AppendNewInst(op, {});
            break;
        case 1:
            block.AppendNewInst(op, {args[0]});
            break;
        case 2:
            block.AppendNewInst(op, {args[0], args[1]});
            break;
        case 3:
            block.AppendNewInst(op, {args[0], args[1], args[2]});
            break;
        case 4:
            block.AppendNewInst(op, {args[0], args[1], args[2], args[3]});
            break;
        default:
            return {};
        }
        block.back().SetName(name);
        previous.push_back(&block.back());
    }
    if (!r.rest.empty())
        return {};
    return block;
}
}  // namespace Dynarmic::IR
