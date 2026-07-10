/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0389
 * Dataset record id: teacher::codenet_072e61e70330e3d0_variant_a::grounded_direct_v1
 * sample_id: codenet_072e61e70330e3d0_variant_a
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
int accumulate_weighted_deviation(const int *signal, const int *weights, int n, int stride, int pivot, int *hit_count)
{
    int i;
    int total = 0;
    int hits = 0;

    if (n <= 0 || stride <= 0) {
        if (hit_count) {
            *hit_count = 0;
        }
        return 0;
    }

    for (i = 0; i < n; ++i) {
        int x = signal[i * stride];
        if (x > pivot) {
            total += (x - pivot) * weights[i];
            hits++;
        } else if (x < pivot) {
            total -= (pivot - x);
        }
    }

    if (hit_count) {
        *hit_count = hits;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_weighted_deviation(const int *signal, const int *weights, int n, int stride, int pivot, int *hit_count)
{
    if (n <= 0 || stride <= 0) {
        if (hit_count) {
            *hit_count = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
    vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);

    vint32m1_t vsum = vzero;
    vint32m1_t vhits = vzero;

    for (size_t i = 0; i < (size_t)n; i += vl) {
        size_t remaining = (size_t)n - i;
        vbool32_t mask = remaining >= vl ? __riscv_vmset_m_b32(vl)
                                         : __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)remaining, vl);

        const int *sigp = signal + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(mask, sigp, byte_stride, vl);
        vint32m1_t vw = __riscv_vle32_v_i32m1_m(mask, weights + i, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vx, pivot, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vx, pivot, vl);
        mgt = __riscv_vmand_mm_b32(mask, mgt, vl);
        mlt = __riscv_vmand_mm_b32(mask, mlt, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vx, pivot, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdiff, vw, vl);

        vint32m1_t vcontrib = vzero;
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vprod, mgt, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdiff, mlt, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, mgt, vl);
        vhits = __riscv_vadd_vv_i32m1(vhits, vhit, vl);
    }

    vsum = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    vhits = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero, vl);

    int total = __riscv_vmv_x_s_i32m1_i32(vsum);
    int hits = __riscv_vmv_x_s_i32m1_i32(vhits);

    if (hit_count) {
        *hit_count = hits;
    }
    return total;
}
