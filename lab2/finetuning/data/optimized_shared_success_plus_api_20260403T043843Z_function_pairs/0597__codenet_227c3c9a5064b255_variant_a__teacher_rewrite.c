/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0597
 * Dataset record id: teacher::codenet_227c3c9a5064b255_variant_a::spill_safe_v1
 * sample_id: codenet_227c3c9a5064b255_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int accumulate_strided_digit_bins(const int *values, int n, int stride, int *bins, int bin_count) {
    int i = 0;
    int checksum = 0;

    if (n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    while (i < n) {
        int v = values[i * stride];
        unsigned int x;
        int digits = 1;
        int idx;

        if (v < 0) {
            x = (unsigned int)(-(v + 1)) + 1u;
        } else {
            x = (unsigned int)v;
        }

        while (x >= 10u) {
            x /= 10u;
            digits++;
        }

        idx = digits;
        if (idx >= bin_count) {
            idx = bin_count - 1;
        }

        if ((v & 1) == 0) {
            bins[idx] += digits;
        } else {
            bins[idx] -= 1;
        }

        checksum += bins[idx];
        i++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_digit_bins(const int *values, int n, int stride, int *bins, int bin_count)
{
    int checksum = 0;

    if (n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    const int active_bins = (bin_count < 11) ? bin_count : 11;
    size_t vl = __riscv_vsetvl_e32m1((size_t)active_bins);
    vint32m1_t vbins = __riscv_vle32_v_i32m1((const int32_t *)(const void *)bins, vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    const int *p = values;
    for (int i = 0; i < n; i++) {
        int v = *p;
        p += stride;

        unsigned int x;
        if (v < 0) {
            x = (unsigned int)(-(v + 1)) + 1u;
        } else {
            x = (unsigned int)v;
        }

        int digits = 1;
        digits += (x >= 10u);
        digits += (x >= 100u);
        digits += (x >= 1000u);
        digits += (x >= 10000u);
        digits += (x >= 100000u);
        digits += (x >= 1000000u);
        digits += (x >= 10000000u);
        digits += (x >= 100000000u);
        digits += (x >= 1000000000u);

        int idx = digits;
        if (idx >= bin_count) {
            idx = bin_count - 1;
        }

        int delta = ((v & 1) == 0) ? digits : -1;

        vbool32_t m = __riscv_vmseq_vx_u32m1_b32(vid, (uint32_t)idx, vl);
        vint32m1_t vbins_add = __riscv_vadd_vx_i32m1(vbins, delta, vl);
        vbins = __riscv_vmerge_vvm_i32m1(vbins, vbins_add, m, vl);

        vint32m1_t vsel = __riscv_vrgather_vx_i32m1(vbins, (size_t)idx, vl);
        int32_t tmp;
        __riscv_vse32_v_i32m1(&tmp, vsel, 1);
        checksum += (int)tmp;
    }

    __riscv_vse32_v_i32m1((int32_t *)(void *)bins, vbins, vl);

    return checksum;
}
