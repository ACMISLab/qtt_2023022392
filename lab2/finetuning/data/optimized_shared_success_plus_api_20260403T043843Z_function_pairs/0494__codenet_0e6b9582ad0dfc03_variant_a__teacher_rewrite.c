/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0494
 * Dataset record id: teacher::codenet_0e6b9582ad0dfc03_variant_a::grounded_direct_v1
 * sample_id: codenet_0e6b9582ad0dfc03_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int accumulate_strided_digit_score(const char *a, int n, int stride, int *score_out) {
    int i;
    int valid_count = 0;
    int score = 0;
    int prev_digit = -1;

    if (!a || !score_out || n < 0 || stride <= 0) {
        return -1;
    }

    for (i = 0; i < n; i += stride) {
        char c = a[i];
        if (c >= '0' && c <= '9') {
            int d = c - '0';
            if (prev_digit >= 0 && d < prev_digit) {
                score += (prev_digit - d);
            } else {
                score += d;
            }
            prev_digit = d;
            valid_count++;
        } else {
            score -= 1;
            prev_digit = -1;
        }
    }

    *score_out = score;
    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_digit_score(const char *a, int n, int stride, int *score_out)
{
    if (!a || !score_out || n < 0 || stride <= 0) {
        return -1;
    }

    const int steps = (n == 0) ? 0 : (int)(((long long)n + (long long)stride - 1LL) / (long long)stride);
    const ptrdiff_t bstride = (ptrdiff_t)stride;

    uint64_t digit_sum = 0;
    uint64_t digit_count = 0;
    uint8_t prev_is_digit = 0;
    uint8_t prev_digit = 0;

    int k = 0;
    while (k < steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - k));
        const uint8_t *base = (const uint8_t *)a + (ptrdiff_t)k * bstride;

        vuint8mf4_t vc = __riscv_vlse8_v_u8mf4(base, bstride, vl);
        vbool32_t ge0 = __riscv_vmsgeu_vx_u8mf4_b32(vc, (uint8_t)'0', vl);
        vbool32_t le9 = __riscv_vmsleu_vx_u8mf4_b32(vc, (uint8_t)'9', vl);
        vbool32_t is_digit = __riscv_vmand_mm_b32(ge0, le9, vl);

        vuint8mf4_t z8 = __riscv_vmv_v_x_u8mf4(0, vl);
        vuint8mf4_t o8 = __riscv_vmv_v_x_u8mf4(1, vl);
        vuint8mf4_t is_digit_u8 = __riscv_vmerge_vvm_u8mf4(z8, o8, is_digit, vl);

        vuint8mf4_t d = __riscv_vsub_vx_u8mf4(vc, (uint8_t)'0', vl);
        vuint8mf4_t prev_d = __riscv_vslide1up_vx_u8mf4(d, prev_digit, vl);
        vuint8mf4_t prev_is = __riscv_vslide1up_vx_u8mf4(is_digit_u8, prev_is_digit, vl);

        vbool32_t prev_valid = __riscv_vmsne_vx_u8mf4_b32(prev_is, 0, vl);
        prev_valid = __riscv_vmand_mm_b32(prev_valid, is_digit, vl);

        vbool32_t lt = __riscv_vmsltu_vv_u8mf4_b32(d, prev_d, vl);
        vbool32_t use_diff = __riscv_vmand_mm_b32(prev_valid, lt, vl);

        vuint8mf4_t diff = __riscv_vsub_vv_u8mf4(prev_d, d, vl);
        vuint8mf4_t contrib = __riscv_vmerge_vvm_u8mf4(d, diff, use_diff, vl);
        contrib = __riscv_vmerge_vvm_u8mf4(z8, contrib, is_digit, vl);

        vuint32m1_t contrib32 = __riscv_vzext_vf4_u32m1(contrib, vl);
        vuint32m1_t count32 = __riscv_vzext_vf4_u32m1(is_digit_u8, vl);

        vuint32m1_t redc = __riscv_vredsum_vs_u32m1_u32m1(contrib32, __riscv_vmv_v_x_u32m1(0, vl), vl);
        vuint32m1_t redn = __riscv_vredsum_vs_u32m1_u32m1(count32, __riscv_vmv_v_x_u32m1(0, vl), vl);
        digit_sum += (uint64_t)__riscv_vmv_x_s_u32m1_u32(redc);
        digit_count += (uint64_t)__riscv_vmv_x_s_u32m1_u32(redn);

        {
            int last_idx = (k + (int)vl - 1) * stride;
            unsigned char lastc = (unsigned char)a[last_idx];
            if (lastc >= '0' && lastc <= '9') {
                prev_is_digit = 1;
                prev_digit = (uint8_t)(lastc - '0');
            } else {
                prev_is_digit = 0;
                prev_digit = 0;
            }
        }

        k += (int)vl;
    }

    int score = (int)((long long)digit_sum - (long long)steps + (long long)digit_count);
    *score_out = score;
    return (int)digit_count;
}
