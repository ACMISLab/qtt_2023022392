/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2674
 * Dataset record id: teacher::codenet_624bb0ce71dc68cc_variant_a::grounded_direct_v1
 * sample_id: codenet_624bb0ce71dc68cc_variant_a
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
int score_strided_quad_sum(const int *data, int length, int stride, int target)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;

    for (int offset = 0; offset < stride && offset < length; ++offset) {
        int ring[4] = {0, 0, 0, 0};
        int filled = 0;
        int slot = 0;
        int sum = 0;

        for (int idx = offset; idx < length; idx += stride) {
            sum -= ring[slot];
            ring[slot] = *(data + idx);
            sum += ring[slot];

            if (filled < 4) {
                ++filled;
            }

            if (filled == 4) {
                int diff = sum - target;
                if (diff == 0) {
                    score += 2;
                } else if (diff == 1 || diff == -1) {
                    ++score;
                } else {
                    --score;
                }
            }

            slot = (slot + 1) & 3;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_quad_sum(const int *data, int length, int stride, int target)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int32_t *data32 = (const int32_t *)data;

    for (int offset = 0; offset < stride && offset < length; ++offset) {
        int count = ((length - 1 - offset) / stride) + 1;
        if (count < 4) {
            continue;
        }

        int windows = count - 3;
        int pos = 3;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)windows);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (windows >= (int)vlmax) {
            const int32_t *base = data32 + offset + pos * stride;
            vint32m1_t v0 = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
            vint32m1_t v1 = __riscv_vlse32_v_i32m1(base - stride, byte_stride, vlmax);
            vint32m1_t v2 = __riscv_vlse32_v_i32m1(base - 2 * stride, byte_stride, vlmax);
            vint32m1_t v3 = __riscv_vlse32_v_i32m1(base - 3 * stride, byte_stride, vlmax);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(v0, v1, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, v2, vlmax);
            sumv = __riscv_vadd_vv_i32m1(sumv, v3, vlmax);

            vint32m1_t diff = __riscv_vsub_vx_i32m1(sumv, target, vlmax);
            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(diff, 0, vlmax);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(diff, 1, vlmax);
            vbool32_t mm1 = __riscv_vmseq_vx_i32m1_b32(diff, -1, vlmax);
            vbool32_t mabs1 = __riscv_vmor_mm_b32(m1, mm1, vlmax);

            vint32m1_t delta = __riscv_vmv_v_x_i32m1(-1, vlmax);
            delta = __riscv_vmerge_vxm_i32m1(delta, 1, mabs1, vlmax);
            delta = __riscv_vmerge_vxm_i32m1(delta, 2, m0, vlmax);

            vacc = __riscv_vadd_vv_i32m1(vacc, delta, vlmax);

            pos += (int)vlmax;
            windows -= (int)vlmax;
        }

        {
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            score += __riscv_vmv_x_s_i32m1_i32(vres);
        }

        if (windows > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)windows);
            const int32_t *base = data32 + offset + pos * stride;
            vint32m1_t v0 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t v1 = __riscv_vlse32_v_i32m1(base - stride, byte_stride, vl);
            vint32m1_t v2 = __riscv_vlse32_v_i32m1(base - 2 * stride, byte_stride, vl);
            vint32m1_t v3 = __riscv_vlse32_v_i32m1(base - 3 * stride, byte_stride, vl);

            vint32m1_t sumv = __riscv_vadd_vv_i32m1(v0, v1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v3, vl);

            vint32m1_t diff = __riscv_vsub_vx_i32m1(sumv, target, vl);
            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(diff, 0, vl);
            vbool32_t m1 = __riscv_vmseq_vx_i32m1_b32(diff, 1, vl);
            vbool32_t mm1 = __riscv_vmseq_vx_i32m1_b32(diff, -1, vl);
            vbool32_t mabs1 = __riscv_vmor_mm_b32(m1, mm1, vl);

            vint32m1_t delta = __riscv_vmv_v_x_i32m1(-1, vl);
            delta = __riscv_vmerge_vxm_i32m1(delta, 1, mabs1, vl);
            delta = __riscv_vmerge_vxm_i32m1(delta, 2, m0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(delta, vzero, vl);
            score += __riscv_vmv_x_s_i32m1_i32(vres);
        }
    }

    return score;
}
