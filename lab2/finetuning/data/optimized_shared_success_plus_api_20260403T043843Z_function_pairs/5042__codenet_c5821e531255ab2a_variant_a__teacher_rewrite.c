/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5042
 * Dataset record id: teacher::codenet_c5821e531255ab2a_variant_a::grounded_direct_v1
 * sample_id: codenet_c5821e531255ab2a_variant_a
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
int step_capped_tail_and_score(int *values, const int *caps, int n, int stride, int *score) {
    if (values == 0 || caps == 0 || score == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = n - 1; i >= 0; --i) {
        if (values[i] >= caps[i]) {
            continue;
        }

        values[i] += 1;
        int prev = values[i];

        for (int k = i + 1; k < n; ++k) {
            int target = prev + 1;
            if (target > caps[k]) {
                target = caps[k];
            }
            int *dst = values + k;
            if (*dst != target) {
                *dst = target;
            }
            prev = *dst;
        }

        int acc = 0;
        int start = i % stride;
        for (int p = start; p < n; p += stride) {
            int delta = values[p] - caps[p];
            if (delta < 0) {
                delta = -delta;
            }
            if (((p - start) / stride) & 1) {
                acc -= delta;
            } else {
                acc += delta;
            }
        }
        *score = acc;
        return 1;
    }

    int acc = 0;
    for (int p = 0; p < n; p += stride) {
        acc += values[p];
    }
    *score = acc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int step_capped_tail_and_score(int *values, const int *caps, int n, int stride, int *score)
{
    if (values == 0 || caps == 0 || score == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = n - 1; i >= 0; --i) {
        if (values[i] >= caps[i]) {
            continue;
        }

        values[i] += 1;
        int prev = values[i];

        for (int k = i + 1; k < n; ++k) {
            int target = prev + 1;
            if (target > caps[k]) {
                target = caps[k];
            }
            if (values[k] != target) {
                values[k] = target;
            }
            prev = values[k];
        }

        const int start = i % stride;
        const int count = 1 + (n - 1 - start) / stride;

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc_even = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc_odd = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int t = 0; t < count; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
            const vint32m1_t vv = __riscv_vlse32_v_i32m1(values + start + (ptrdiff_t)t * (ptrdiff_t)stride, byte_stride, vl);
            const vint32m1_t vc = __riscv_vlse32_v_i32m1(caps + start + (ptrdiff_t)t * (ptrdiff_t)stride, byte_stride, vl);
            const vint32m1_t diff = __riscv_vsub_vv_i32m1(vv, vc, vl);

            const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            const vint32m1_t vneg = __riscv_vneg_v_i32m1(diff, vl);
            const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(diff, vneg, mneg, vl);

            const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            const vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
            const vuint32m1_t vpar = __riscv_vand_vx_u32m1(vind, 1u, vl);
            const vbool32_t modd = __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vl);
            const vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t veven = __riscv_vmerge_vvm_i32m1(vzero, vabs, meven, vl);
            const vint32m1_t vodd = __riscv_vmerge_vvm_i32m1(vzero, vabs, modd, vl);
            vacc_even = __riscv_vadd_vv_i32m1(vacc_even, veven, vl);
            vacc_odd = __riscv_vadd_vv_i32m1(vacc_odd, vodd, vl);
            t += (int)vl;
        }

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint32m1_t red_even = __riscv_vredsum_vs_i32m1_i32m1(vacc_even, vzero, vlmax);
        const vint32m1_t red_odd = __riscv_vredsum_vs_i32m1_i32m1(vacc_odd, vzero, vlmax);
        *score = __riscv_vmv_x_s_i32m1_i32(red_even) - __riscv_vmv_x_s_i32m1_i32(red_odd);
        return 1;
    }

    const int count = 1 + (n - 1) / stride;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    for (int t = 0; t < count; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - t));
        const vint32m1_t vv = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)t * (ptrdiff_t)stride, byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vv, vl);
        t += (int)vl;
    }

    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    *score = __riscv_vmv_x_s_i32m1_i32(red);
    return 0;
}
