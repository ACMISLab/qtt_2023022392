/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3665
 * Dataset record id: teacher::codenet_8c7567a332b90b0f_variant_a::grounded_direct_v1
 * sample_id: codenet_8c7567a332b90b0f_variant_a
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
long long count_strided_quadruple_sum(const int *values, int len, int stride, int target) {
    enum { SUM_MIN = -4096, SUM_MAX = 4096, HIST_SIZE = 8193 };
    int pair_hist[HIST_SIZE];
    long long count = 0;

    if (values == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < HIST_SIZE; ++i) {
        pair_hist[i] = 0;
    }

    for (int k = stride; k < len - stride; k += stride) {
        int j = k - stride;

        for (int i = 0; i < j; i += stride) {
            int sum_ij = values[i] + values[j];
            if (sum_ij >= SUM_MIN && sum_ij <= SUM_MAX) {
                pair_hist[sum_ij - SUM_MIN] += 1;
            }
        }

        for (int l = k + stride; l < len; l += stride) {
            int need = target - (values[k] + values[l]);
            if (need >= SUM_MIN && need <= SUM_MAX) {
                count += (long long)pair_hist[need - SUM_MIN];
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_quadruple_sum(const int *values, int len, int stride, int target)
{
    enum { SUM_MIN = -4096, SUM_MAX = 4096, HIST_SIZE = 8193 };
    int pair_hist[HIST_SIZE];
    long long count = 0;

    if (values == 0 || len <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < HIST_SIZE; ++i) {
        pair_hist[i] = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int k = stride; k < len - stride; k += stride) {
        int j = k - stride;
        int vj = values[j];

        for (int i = 0; i < j; i += stride) {
            int sum_ij = values[i] + vj;
            if ((unsigned)(sum_ij - SUM_MIN) <= (unsigned)(SUM_MAX - SUM_MIN)) {
                pair_hist[sum_ij - SUM_MIN] += 1;
            }
        }

        int vk = values[k];
        const int l0 = k + stride;
        if (l0 >= len) {
            continue;
        }

        const int remain_total = (len - l0 + stride - 1) / stride;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)remain_total);
        const size_t vec_elems = (vlmax == 0) ? 0 : ((size_t)remain_total / vlmax) * vlmax;

        const size_t vl = vlmax;
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl);

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        for (size_t idx = 0; idx < vec_elems; idx += vlmax) {
            const int32_t *pl = (const int32_t *)values + (ptrdiff_t)l0 +
                                (ptrdiff_t)idx * (ptrdiff_t)stride;
            const vint32m1_t v_l = __riscv_vlse32_v_i32m1(pl, byte_stride, vl);

            const vint32m1_t vsum = __riscv_vadd_vx_i32m1(v_l, vk, vl);
            const vint32m1_t vneed = __riscv_vsub_vv_i32m1(vtarget, vsum, vl);

            const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vneed, SUM_MIN, vl);
            const vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vneed, SUM_MAX, vl);
            const vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge, m_le, vl);

            vint32m1_t vindex = __riscv_vadd_vx_i32m1(vneed, -SUM_MIN, vl);
            vindex = __riscv_vmax_vx_i32m1(vindex, 0, vl);
            vindex = __riscv_vmin_vx_i32m1(vindex, HIST_SIZE - 1, vl);

            const vint32m1_t voff_i = __riscv_vsll_vx_i32m1(vindex, 2, vl);
            const vuint32m1_t voff = __riscv_vreinterpret_v_i32m1_u32m1(voff_i);

            vint32m1_t vcnt = __riscv_vluxei32_v_i32m1((const int32_t *)pair_hist, voff, vl);
            const vint32m1_t vmask = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_valid, vl);
            vcnt = __riscv_vmul_vv_i32m1(vcnt, vmask, vl);

            const vint64m2_t vcnt64 = __riscv_vwadd_vx_i64m2(vcnt, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vcnt64, vl);
        }

        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl);
        int64_t partial[1];
        __riscv_vse64_v_i64m1(partial, vred, 1);
        count += (long long)partial[0];

        for (int l = l0 + (int)(vec_elems * (size_t)stride); l < len; l += stride) {
            int need = target - (vk + values[l]);
            if ((unsigned)(need - SUM_MIN) <= (unsigned)(SUM_MAX - SUM_MIN)) {
                count += (long long)pair_hist[need - SUM_MIN];
            }
        }
    }

    return count;
}
