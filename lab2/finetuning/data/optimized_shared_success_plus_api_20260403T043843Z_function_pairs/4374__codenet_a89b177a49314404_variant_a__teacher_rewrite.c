/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4374
 * Dataset record id: teacher::codenet_a89b177a49314404_variant_a::grounded_direct_v1
 * sample_id: codenet_a89b177a49314404_variant_a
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
int reduce_strided_agreement(const int *x, const int *y, int length, int stride, int limit) {
    int reward = 0;
    int penalty = 0;
    for (int i = 0; i < length; ++i) {
        int idx = i * stride;
        int diff = x[idx] - y[idx];
        if (diff < 0) {
            diff = -diff;
        }
        if (diff <= limit) {
            reward += (limit - diff) + 1;
        } else {
            penalty += diff - limit;
        }
    }
    return reward - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_agreement(const int *x, const int *y, int length, int stride, int limit)
{
    if (length <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1((const int32_t *)(y + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vx, vy, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);

        vbool32_t m_reward = __riscv_vmsle_vx_i32m1_b32(vdiff, limit, vl);
        vint32m1_t vlimit = __riscv_vmv_v_x_i32m1(limit, vl);
        vint32m1_t vcontrib = __riscv_vsub_vv_i32m1(vlimit, vdiff, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vone, m_reward, vl);
        vcontrib = __riscv_vadd_vv_i32m1(vcontrib, vinc, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
