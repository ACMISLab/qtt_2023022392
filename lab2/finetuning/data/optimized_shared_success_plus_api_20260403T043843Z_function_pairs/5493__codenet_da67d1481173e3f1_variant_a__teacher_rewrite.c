/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5493
 * Dataset record id: teacher::codenet_da67d1481173e3f1_variant_a::grounded_direct_v1
 * sample_id: codenet_da67d1481173e3f1_variant_a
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
int summarize_strided_signal(const int *src, int n, int stride, int bins, int *bin_count, int *first_seen) {
    if (src == 0 || bin_count == 0 || first_seen == 0 || n <= 0 || stride <= 0 || bins <= 0) {
        return -1;
    }

    for (int b = 0; b < bins; ++b) {
        bin_count[b] = 0;
        first_seen[b] = -1;
    }

    int offset = 0;
    for (int i = 0; i < n; ++i, offset += stride) {
        int v = src[offset];
        if (v < 0) {
            continue;
        }

        int b = v % bins;
        if (bin_count[b] == 0) {
            first_seen[b] = i;
        }
        bin_count[b] += 1;

        if ((v & 1) == 0 && b + 1 < bins) {
            bin_count[b + 1] += 1;
        }
    }

    int best_bin = 0;
    for (int b = 1; b < bins; ++b) {
        if (bin_count[b] > bin_count[best_bin]) {
            best_bin = b;
        }
    }

    return best_bin;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_signal(const int *src, int n, int stride, int bins, int *bin_count, int *first_seen)
{
    if (src == 0 || bin_count == 0 || first_seen == 0 || n <= 0 || stride <= 0 || bins <= 0) {
        return -1;
    }

    int b = 0;
    while (b < bins) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bins - b));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(bin_count + b, vzero, vl);
        __riscv_vse32_v_i32m1(first_seen + b, vneg1, vl);
        b += (int)vl;
    }

    int offset = 0;
    for (int i = 0; i < n; ++i, offset += stride) {
        int v = src[offset];
        if (v < 0) {
            continue;
        }

        int bin = v % bins;
        if (bin_count[bin] == 0) {
            first_seen[bin] = i;
        }
        bin_count[bin] += 1;

        if ((v & 1) == 0 && bin + 1 < bins) {
            bin_count[bin + 1] += 1;
        }
    }

    const int32_t *bin32 = (const int32_t *)bin_count;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)bins);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const int32_t min_i32 = (int32_t)(-2147483647 - 1);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(min_i32, vlmax);
    vint32m1_t vmax = vmin;

    for (int i = 0; i < bins; i += (int)vlmax) {
        int rem = bins - i;
        if (rem >= (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(bin32 + i, vlmax);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vlmax);
        } else {
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, bin32 + i, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vmin, v, m, vlmax);
            vmax = __riscv_vmax_vv_i32m1(vmax, v, vlmax);
        }
    }

    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vmin, vlmax);
    int32_t max_count = __riscv_vmv_x_s_i32m1_i32(vred);

    for (int i = 0; i < bins; i += (int)vlmax) {
        int rem = bins - i;
        int r = rem < (int)vlmax ? rem : (int)vlmax;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)r, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, bin32 + i, vlmax);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(v, max_count, vlmax);
        meq = __riscv_vmand_mm_b32(meq, m_active, vlmax);
        long pos = __riscv_vfirst_m_b32(meq, vlmax);
        if (pos >= 0) {
            return i + (int)pos;
        }
    }

    return 0;
}
