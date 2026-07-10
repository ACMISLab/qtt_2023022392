/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1609
 * Dataset record id: teacher::codenet_396e181832abd7fe_variant_a::grounded_direct_v1
 * sample_id: codenet_396e181832abd7fe_variant_a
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
int reduce_pair_stream_strided(const int *pairs, int pair_count, int stride, int limit, int *out_values)
{
    int i = 0;
    int out_idx = 0;
    int checksum = 0;

    if (stride < 1) {
        stride = 1;
    }

    while (i < pair_count) {
        const int *p = pairs + (i * 2);
        int a = p[0];
        int b = p[1];
        int diff = a - b;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > limit) {
            out_values[out_idx] = diff;
            checksum += diff;
        } else {
            int blend = (a + b) / 2;
            out_values[out_idx] = blend;
            checksum += blend;
        }

        out_idx++;
        i += stride;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_pair_stream_strided(const int *pairs, int pair_count, int stride, int limit, int *out_values)
{
    int i = 0;
    int out_idx = 0;

    if (stride < 1) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < pair_count) {
        int remaining_iters = (pair_count - i + stride - 1) / stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_iters);

        const int32_t *base_a = (const int32_t *)(pairs + (i * 2));
        const int32_t *base_b = base_a + 1;

        vint32m1_t va = __riscv_vlse32_v_i32m1(base_a, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(base_b, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, neg, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vabs, limit, vl);
        vint32m1_t vsum_ab = __riscv_vadd_vv_i32m1(va, vb, vl);
        vint32m1_t vavg = __riscv_vdiv_vx_i32m1(vsum_ab, 2, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vavg, vabs, m_gt, vl);

        __riscv_vse32_v_i32m1((int32_t *)(out_values + out_idx), vout, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);

        out_idx += (int)vl;
        i += stride * (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
