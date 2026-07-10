/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6159
 * Dataset record id: teacher::codenet_94f6351d46f771c6_simple_seed::whitelist_strict_v1
 * sample_id: codenet_94f6351d46f771c6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int solve(const int *digits, int len, int n) {
    int ma = 0;
    int d = 9;
    while (d >= 0) {
        int i = 0;
        while (i < len) {
            if (*(digits + i) == d) {
                ma = ma * 10 + d;
            }
            ++i;
        }
        --d;
    }
    while (len < n) {
        ma *= 10;
        ++len;
    }
    return ma;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *digits, int len, int n)
{
    int ma = 0;
    int counts[10] = {0};

    if (len > 0) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)len);
        const int vec_step = (int)vl;
        const int limit = len - (len % vec_step);

        const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);

        vuint32m1_t acc0 = vzero;
        vuint32m1_t acc1 = vzero;
        vuint32m1_t acc2 = vzero;
        vuint32m1_t acc3 = vzero;
        vuint32m1_t acc4 = vzero;
        vuint32m1_t acc5 = vzero;
        vuint32m1_t acc6 = vzero;
        vuint32m1_t acc7 = vzero;
        vuint32m1_t acc8 = vzero;
        vuint32m1_t acc9 = vzero;

        for (int i = 0; i < limit; i += vec_step) {
            const vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)(digits + i), vl);

            vbool32_t m;
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 0, vl);
            acc0 = __riscv_vadd_vv_u32m1(acc0, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 1, vl);
            acc1 = __riscv_vadd_vv_u32m1(acc1, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 2, vl);
            acc2 = __riscv_vadd_vv_u32m1(acc2, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 3, vl);
            acc3 = __riscv_vadd_vv_u32m1(acc3, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 4, vl);
            acc4 = __riscv_vadd_vv_u32m1(acc4, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 5, vl);
            acc5 = __riscv_vadd_vv_u32m1(acc5, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 6, vl);
            acc6 = __riscv_vadd_vv_u32m1(acc6, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 7, vl);
            acc7 = __riscv_vadd_vv_u32m1(acc7, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 8, vl);
            acc8 = __riscv_vadd_vv_u32m1(acc8, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
            m = __riscv_vmseq_vx_i32m1_b32(vdig, 9, vl);
            acc9 = __riscv_vadd_vv_u32m1(acc9, __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl), vl);
        }

        uint32_t tmp;
        vuint32m1_t vsum;

        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc0, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[0] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc1, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[1] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc2, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[2] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc3, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[3] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc4, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[4] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc5, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[5] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc6, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[6] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc7, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[7] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc8, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[8] = (int)tmp;
        vsum = __riscv_vredsum_vs_u32m1_u32m1(acc9, vzero, vl);
        __riscv_vse32_v_u32m1(&tmp, vsum, 1);
        counts[9] = (int)tmp;

        for (int i = limit; i < len; ++i) {
            const int x = digits[i];
            if ((unsigned)x < 10u) {
                counts[x] += 1;
            }
        }
    }

    for (int d = 9; d >= 0; --d) {
        int c = counts[d];
        while (c-- > 0) {
            ma = ma * 10 + d;
        }
    }

    while (len < n) {
        ma *= 10;
        ++len;
    }

    return ma;
}
