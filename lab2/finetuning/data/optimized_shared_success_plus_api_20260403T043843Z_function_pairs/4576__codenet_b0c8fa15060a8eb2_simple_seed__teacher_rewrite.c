/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4576
 * Dataset record id: teacher::codenet_b0c8fa15060a8eb2_simple_seed::grounded_direct_v1
 * sample_id: codenet_b0c8fa15060a8eb2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int calc(const char *s, int n) {
    int num = 0;
    int i;
    for (i = 0; i < n; ++i) {
        int d = s[i] - '0';
        int has_mul = (d >= 2 && d <= 9 && i + 1 < n);
        int pos = i + has_mul;
        int unit = (s[pos] == 'm') * 1000 + (s[pos] == 'c') * 100 + (s[pos] == 'x') * 10 + (s[pos] == 'i');
        num += (has_mul ? d : 1) * unit;
        i += has_mul;
    }
    return num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const char *s, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e8mf4((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    int suppress = 0;

    for (; i + (int)vl <= n; i += (int)vl) {
        const int carry_in = suppress;

        vuint8mf4_t vc = __riscv_vle8_v_u8mf4((const uint8_t *)(s + i), vl);

        vint32m1_t unit = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t mask_m = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'m', vl);
        unit = __riscv_vmerge_vvm_i32m1(unit, __riscv_vmv_v_x_i32m1(1000, vl), mask_m, vl);
        vbool32_t mask_c = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'c', vl);
        unit = __riscv_vmerge_vvm_i32m1(unit, __riscv_vmv_v_x_i32m1(100, vl), mask_c, vl);
        vbool32_t mask_x = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'x', vl);
        unit = __riscv_vmerge_vvm_i32m1(unit, __riscv_vmv_v_x_i32m1(10, vl), mask_x, vl);
        vbool32_t mask_i = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'i', vl);
        unit = __riscv_vmerge_vvm_i32m1(unit, __riscv_vmv_v_x_i32m1(1, vl), mask_i, vl);

        vbool32_t mask_ge2 = __riscv_vmsgeu_vx_u8mf4_b32(vc, (uint8_t)'2', vl);
        vbool32_t mask_le9 = __riscv_vmsleu_vx_u8mf4_b32(vc, (uint8_t)'9', vl);
        vbool32_t mask_digit = __riscv_vmand_mm_b32(mask_ge2, mask_le9, vl);

        vuint8mf4_t ones_u8 = __riscv_vmv_v_x_u8mf4(1, vl);
        vuint8mf4_t zeros_u8 = __riscv_vmv_v_x_u8mf4(0, vl);
        vuint8mf4_t a = __riscv_vmerge_vvm_u8mf4(zeros_u8, ones_u8, mask_digit, vl);
        vuint8mf4_t b = a;

        for (size_t off = 1; off < vl; off <<= 1) {
            vuint8mf4_t a_prev = __riscv_vslideup_vx_u8mf4(ones_u8, a, off, vl);
            vuint8mf4_t b_prev = __riscv_vslideup_vx_u8mf4(zeros_u8, b, off, vl);
            vuint8mf4_t tmp = __riscv_vand_vv_u8mf4(a, b_prev, vl);
            b = __riscv_vxor_vv_u8mf4(tmp, b, vl);
            a = __riscv_vand_vv_u8mf4(a, a_prev, vl);
        }

        vuint8mf4_t mul_start = carry_in ? __riscv_vxor_vv_u8mf4(a, b, vl) : b;
        vbool32_t mask_mulstart = __riscv_vmseq_vx_u8mf4_b32(mul_start, 1, vl);

        vuint8mf4_t carry_vec = __riscv_vmv_v_x_u8mf4((uint8_t)carry_in, vl);
        vuint8mf4_t suppressed = __riscv_vslideup_vx_u8mf4(carry_vec, mul_start, 1, vl);
        vuint8mf4_t active = __riscv_vxor_vv_u8mf4(suppressed, ones_u8, vl);
        vbool32_t mask_active = __riscv_vmseq_vx_u8mf4_b32(active, 1, vl);

        uint8_t nxt = 0;
        if (i + (int)vl < n) {
            nxt = (uint8_t)(unsigned char)s[i + (int)vl];
        }
        int32_t next_unit = (int32_t)(nxt == (uint8_t)'m') * 1000 +
                            (int32_t)(nxt == (uint8_t)'c') * 100 +
                            (int32_t)(nxt == (uint8_t)'x') * 10 +
                            (int32_t)(nxt == (uint8_t)'i');
        vint32m1_t unit_next = __riscv_vslide1down_vx_i32m1(unit, next_unit, vl);

        vint32m1_t mul = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t mask_d2 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'2', vl);
        mask_d2 = __riscv_vmand_mm_b32(mask_d2, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 2, vl), mask_d2, vl);
        vbool32_t mask_d3 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'3', vl);
        mask_d3 = __riscv_vmand_mm_b32(mask_d3, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 3, vl), mask_d3, vl);
        vbool32_t mask_d4 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'4', vl);
        mask_d4 = __riscv_vmand_mm_b32(mask_d4, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 4, vl), mask_d4, vl);
        vbool32_t mask_d5 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'5', vl);
        mask_d5 = __riscv_vmand_mm_b32(mask_d5, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 5, vl), mask_d5, vl);
        vbool32_t mask_d6 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'6', vl);
        mask_d6 = __riscv_vmand_mm_b32(mask_d6, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 6, vl), mask_d6, vl);
        vbool32_t mask_d7 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'7', vl);
        mask_d7 = __riscv_vmand_mm_b32(mask_d7, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 7, vl), mask_d7, vl);
        vbool32_t mask_d8 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'8', vl);
        mask_d8 = __riscv_vmand_mm_b32(mask_d8, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 8, vl), mask_d8, vl);
        vbool32_t mask_d9 = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)'9', vl);
        mask_d9 = __riscv_vmand_mm_b32(mask_d9, mask_mulstart, vl);
        mul = __riscv_vmerge_vvm_i32m1(mul, __riscv_vmul_vx_i32m1(unit_next, 9, vl), mask_d9, vl);

        vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(unit, mul, mask_mulstart, vl);
        contrib = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), contrib, mask_active, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, contrib, vl);

        vuint8mf4_t last = __riscv_vslidedown_vx_u8mf4(mul_start, vl - 1, vl);
        suppress = (int)__riscv_vmv_x_s_u8mf4_u8(last);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vnum = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int num = __riscv_vmv_x_s_i32m1_i32(vnum);

    for (int j = i; j < n; ++j) {
        if (suppress) {
            suppress = 0;
            continue;
        }
        int d = (int)s[j] - (int)'0';
        int has_mul = (d >= 2 && d <= 9 && (j + 1) < n);
        int pos = j + has_mul;
        int unit_s = (s[pos] == 'm') * 1000 + (s[pos] == 'c') * 100 + (s[pos] == 'x') * 10 + (s[pos] == 'i');
        num += (has_mul ? d : 1) * unit_s;
        j += has_mul;
    }

    return num;
}
