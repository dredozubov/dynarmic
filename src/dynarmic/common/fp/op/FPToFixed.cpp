/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/fp/op/FPToFixed.h"

#include <climits>
#include <fmt/format.h>
#include <mcl/assert.hpp>
#include <mcl/bit/bit_count.hpp>
#include <mcl/bit/bit_field.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/mantissa_util.h"
#include "dynarmic/common/fp/process_exception.h"
#include "dynarmic/common/fp/rounding_mode.h"
#include "dynarmic/common/fp/unpacked.h"
#include "dynarmic/common/safe_ops.h"

namespace Dynarmic::FP {

template<typename FPT>
u64 FPToFixed(size_t ibits, FPT op, size_t fbits, bool unsigned_, FPCR fpcr, RoundingMode rounding, FPSR& fpsr) {
    ASSERT(rounding != RoundingMode::ToOdd);
    ASSERT(ibits <= 64);
    ASSERT(fbits <= ibits);

    auto [type, sign, value] = FPUnpack<FPT>(op, fpcr, fpsr);

    if (type == FPType::SNaN || type == FPType::QNaN) {
        FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
    }

    // Handle zero
    if (value.mantissa == 0) {
        return 0;
    }

    if (sign && unsigned_) {
        FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
        return 0;
    }

    // value *= 2.0^fbits and reshift the decimal point back to bit zero.
    int exponent = value.exponent + static_cast<int>(fbits) - normalized_point_position;

    u64 int_result = sign ? Safe::Negate<u64>(value.mantissa) : static_cast<u64>(value.mantissa);
    const ResidualError error = ResidualErrorOnRightShift(int_result, -exponent);
    int_result = Safe::ArithmeticShiftLeft(int_result, exponent);

    bool round_up = false;
    switch (rounding) {
    case RoundingMode::ToNearest_TieEven:
        round_up = error > ResidualError::Half || (error == ResidualError::Half && mcl::bit::get_bit<0>(int_result));
        break;
    case RoundingMode::TowardsPlusInfinity:
        round_up = error != ResidualError::Zero;
        break;
    case RoundingMode::TowardsMinusInfinity:
        round_up = false;
        break;
    case RoundingMode::TowardsZero:
        round_up = error != ResidualError::Zero && mcl::bit::most_significant_bit(int_result);
        break;
    case RoundingMode::ToNearest_TieAwayFromZero:
        round_up = error > ResidualError::Half || (error == ResidualError::Half && !mcl::bit::most_significant_bit(int_result));
        break;
    case RoundingMode::ToOdd:
        UNREACHABLE();
    }

    if (round_up) {
        int_result++;
    }

    // Detect Overflow
    const int min_exponent_for_overflow = static_cast<int>(ibits) - static_cast<int>(mcl::bit::highest_set_bit(value.mantissa + (round_up ? Safe::LogicalShiftRight<u64>(1, exponent) : 0))) - (unsigned_ ? 0 : 1);
    if (exponent >= min_exponent_for_overflow) {
        // Positive overflow
        if (unsigned_ || !sign) {
            FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
            return mcl::bit::ones<u64>(ibits - (unsigned_ ? 0 : 1));
        }

        // Negative overflow
        const u64 min_value = Safe::Negate<u64>(static_cast<u64>(1) << (ibits - 1));
        if (!(exponent == min_exponent_for_overflow && int_result == min_value)) {
            FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
            return static_cast<u64>(1) << (ibits - 1);
        }
    }

    if (error != ResidualError::Zero) {
        FPProcessException(FPExc::Inexact, fpcr, fpsr);
    }
    return int_result & mcl::bit::ones<u64>(ibits);
}

template u64 FPToFixed<u16>(size_t ibits, u16 op, size_t fbits, bool unsigned_, FPCR fpcr, RoundingMode rounding, FPSR& fpsr);
template u64 FPToFixed<u32>(size_t ibits, u32 op, size_t fbits, bool unsigned_, FPCR fpcr, RoundingMode rounding, FPSR& fpsr);
template u64 FPToFixed<u64>(size_t ibits, u64 op, size_t fbits, bool unsigned_, FPCR fpcr, RoundingMode rounding, FPSR& fpsr);

u64 FPToFixedJS(u64 op, FPCR fpcr, FPSR& fpsr) {
    auto [type, sign, value] = FPUnpack<u64>(op, fpcr, fpsr);
    (void)value;

    if (type == FPType::SNaN || type == FPType::QNaN || type == FPType::Infinity) {
        FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
        return 0;
    }

    if (type == FPType::Zero) {
        const u32 nzcv = sign ? 0u : (1u << 30);
        return static_cast<u64>(nzcv) << 32;
    }

    const u64 exp = (op >> 52) & 0x7ffULL;
    const u64 frac = op & 0xfffffffffffffULL;
    const int e = (exp == 0) ? -1022 : static_cast<int>(exp) - 1023;
    const u64 sig = (exp == 0) ? frac : ((u64{1} << 52) | frac);
    const int shift = e - 52;

    if (shift >= 32) {
        FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
        return 0;
    }

    if (shift >= 0) {
        const u32 mag = static_cast<u32>((sig << shift) & 0xffffffffULL);
        const u32 res = sign ? static_cast<u32>(0u - mag) : mag;
        FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
        return static_cast<u64>(res);
    }

    if (shift >= -52) {
        const unsigned rshift = static_cast<unsigned>(-shift);
        const u64 int_mag = sig >> rshift;
        const u64 rem = sig & ((u64{1} << rshift) - 1);
        const s64 signed_int = sign ? -static_cast<s64>(int_mag) : static_cast<s64>(int_mag);
        const u32 res = static_cast<u32>(signed_int);
        if (signed_int < INT32_MIN || signed_int > INT32_MAX) {
            FPProcessException(FPExc::InvalidOp, fpcr, fpsr);
            return static_cast<u64>(res);
        }
        if (rem != 0) {
            FPProcessException(FPExc::Inexact, fpcr, fpsr);
            return static_cast<u64>(res);
        }
        return (static_cast<u64>(1u << 30) << 32) | static_cast<u64>(res);
    }

    FPProcessException(FPExc::Inexact, fpcr, fpsr);
    return 0;
}

}  // namespace Dynarmic::FP
