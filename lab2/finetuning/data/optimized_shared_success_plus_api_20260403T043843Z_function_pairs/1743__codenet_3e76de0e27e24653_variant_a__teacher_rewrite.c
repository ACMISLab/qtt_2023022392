/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1743
 * Dataset record id: teacher::codenet_3e76de0e27e24653_variant_a::grounded_direct_v1
 * sample_id: codenet_3e76de0e27e24653_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int analyze_decimal_stride(const int *src, int n, int stride, int *is_zero_repr, int *digit_sum_out) {
    if (src == 0 || is_zero_repr == 0 || digit_sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    const char reference[] = "0";
    int matches = 0;
    int out_idx = 0;

    for (int i = 0; i < n; i += stride) {
        unsigned int value;
        if (src[i] < 0) {
            long long tmp = -(long long)src[i];
            value = (unsigned int)tmp;
        } else {
            value = (unsigned int)src[i];
        }

        char digits[16];
        int len = 0;

        if (value == 0U) {
            digits[len++] = '0';
        } else {
            while (value > 0U && len < (int)sizeof(digits)) {
                digits[len++] = (char)('0' + (value % 10U));
                value /= 10U;
            }
            for (int l = 0, r = len - 1; l < r; ++l, --r) {
                char t = digits[l];
                digits[l] = digits[r];
                digits[r] = t;
            }
        }

        int same = (len == 1);
        for (int k = 0; k < len && k < 1; ++k) {
            if (digits[k] != reference[k]) {
                same = 0;
            }
        }

        int digit_sum = 0;
        for (int k = 0; k < len; ++k) {
            digit_sum += digits[k] - '0';
        }

        is_zero_repr[out_idx] = same;
        digit_sum_out[out_idx] = same ? 0 : digit_sum;

        if (same) {
            matches++;
        }
        out_idx++;
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_decimal_stride(const int *src, int n, int stride, int *is_zero_repr, int *digit_sum_out)
{
    if (src == 0 || is_zero_repr == 0 || digit_sum_out == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int count = (int)(((long)n + (long)stride - 1L) / (long)stride);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    vint32m1_t vmatch = vzero;
    for (int processed = 0; processed < count; processed += (int)vlmax) {
        const size_t rem = (size_t)(count - processed);
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid_u, (uint32_t)rem, vlmax);

        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)processed * (ptrdiff_t)stride);
        const vint32m1_t vin = __riscv_vlse32_v_i32m1_m(m, base, byte_stride, vlmax);

        vbool32_t mneg_in = __riscv_vmslt_vx_i32m1_b32(vin, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vlmax);
        vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vin, vneg, mneg_in, vlmax);
        vuint32m1_t x = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);

        const vbool32_t mz = __riscv_vmseq_vx_u32m1_b32(x, 0u, vlmax);
        const vbool32_t mz_active = __riscv_vmand_mm_b32(mz, m, vlmax);
        const vint32m1_t v_is_zero = __riscv_vmerge_vxm_i32m1(vzero, 1, mz_active, vlmax);

        vint32m1_t vsum = vzero;
        for (int iter = 0; iter < 10; ++iter) {
            vuint32m1_t digit = __riscv_vremu_vx_u32m1(x, 10u, vlmax);
            x = __riscv_vdivu_vx_u32m1(x, 10u, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vreinterpret_v_u32m1_i32m1(digit), vlmax);
        }

        __riscv_vse32_v_i32m1_m(m, (int32_t *)(is_zero_repr + processed), v_is_zero, vlmax);
        __riscv_vse32_v_i32m1_m(m, (int32_t *)(digit_sum_out + processed), vsum, vlmax);
        vmatch = __riscv_vadd_vv_i32m1(vmatch, v_is_zero, vlmax);
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmatch, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
