/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3416
 * Dataset record id: teacher::codenet_8190ed4aa42cbc75_variant_a::grounded_direct_v1
 * sample_id: codenet_8190ed4aa42cbc75_variant_a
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
int reduce_strided_deviation(const int *input, const int *baseline, int n, int stride, int clamp)
{
    if (input == 0 || baseline == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int iter = 0;
    int score = 0;

    while (idx < n) {
        int diff = *(input + idx) - *(baseline + idx);
        int mag = diff < 0 ? -diff : diff;

        if (mag > clamp) {
            int excess = mag - clamp;
            score += excess * excess * (iter + 1);
        } else {
            score += mag;
        }

        idx += stride;
        iter++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_deviation(const int *input, const int *baseline, int n, int stride, int clamp)
{
    if (input == 0 || baseline == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int iter = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (idx < n) {
        int remaining = (n - idx + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t v_in = __riscv_vlse32_v_i32m1(input + idx, byte_stride, vl);
        vint32m1_t v_base = __riscv_vlse32_v_i32m1(baseline + idx, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v_in, v_base, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
        vint32m1_t vmag = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vmag, clamp, vl);
        vint32m1_t vexcess = __riscv_vsub_vx_i32m1(vmag, clamp, vl);
        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vexcess, vexcess, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t viter = __riscv_vadd_vx_i32m1(
            __riscv_vreinterpret_v_u32m1_i32m1(vid), iter + 1, vl);
        vint32m1_t vweighted = __riscv_vmul_vv_i32m1(vsq, viter, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vmag, vweighted, mgt, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        idx += (int)vl * stride;
        iter += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vsum);
}
