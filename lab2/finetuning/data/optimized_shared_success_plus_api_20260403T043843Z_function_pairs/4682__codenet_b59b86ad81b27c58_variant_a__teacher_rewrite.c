/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4682
 * Dataset record id: teacher::codenet_b59b86ad81b27c58_variant_a::grounded_direct_v1
 * sample_id: codenet_b59b86ad81b27c58_variant_a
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
int refine_bins_with_stride(const int *samples, int *bins, int n, int stride, int threshold) {
    if (!samples || !bins || n <= 0 || stride <= 0) return 0;

    int total = 0;
    int b = 0;
    for (int i = 0; i < n; i += stride) {
        int x = samples[i];
        int v = bins[b];

        if (x > threshold) {
            v += x - threshold;
        } else if (x == threshold) {
            v += 1;
        } else {
            int drop = threshold - x;
            v -= drop;
            if (v < 0) {
                v = 0;
            }
        }

        bins[b] = v;
        total += v;
        ++b;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_bins_with_stride(const int *samples, int *bins, int n, int stride, int threshold)
{
    if (!samples || !bins || n <= 0 || stride <= 0) return 0;

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int b = 0; b < count; b += (int)vlmax) {
        uint32_t remaining = (uint32_t)(count - b);
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

        const int *sptr = samples + (ptrdiff_t)b * (ptrdiff_t)stride;
        int *bptr = bins + b;

        vint32m1_t vx = __riscv_vlse32_v_i32m1_m(active, sptr, byte_stride, vlmax);
        vint32m1_t vb = __riscv_vle32_v_i32m1_m(active, bptr, vlmax);
        vx = __riscv_vmerge_vvm_i32m1(vzero, vx, active, vlmax);
        vb = __riscv_vmerge_vvm_i32m1(vzero, vb, active, vlmax);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vx, threshold, vlmax);
        vdiff = __riscv_vadd_vv_i32m1(vb, vdiff, vlmax);

        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vx, threshold, vlmax);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vx, threshold, vlmax);

        vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vdiff, 0, vlmax);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vdiff, vclamp, mlt, vlmax);

        vint32m1_t veq = __riscv_vadd_vx_i32m1(vb, 1, vlmax);
        vout = __riscv_vmerge_vvm_i32m1(vout, veq, meq, vlmax);

        __riscv_vse32_v_i32m1_m(active, bptr, vout, vlmax);

        vint32m1_t vout_masked = __riscv_vmerge_vvm_i32m1(vzero, vout, active, vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout_masked, vlmax);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
