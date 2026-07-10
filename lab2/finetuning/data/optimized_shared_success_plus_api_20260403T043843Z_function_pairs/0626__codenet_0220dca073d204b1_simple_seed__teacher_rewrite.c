/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0626
 * Dataset record id: teacher::codenet_0220dca073d204b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_0220dca073d204b1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int count_column_majority_sum(const int *pai, int R, int C) {
    int cnt = 0;
    for (int i = 0; i < C; ++i) {
        int temp = 0;
        for (int j = 0; j < R; ++j) {
            temp += pai[j * C + i];
        }
        cnt += (temp > (R - temp)) ? temp : (R - temp);
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_column_majority_sum(const int *pai, int R, int C)
{
    int cnt = 0;

    for (int i = 0; i < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            const int32_t *base = (const int32_t *)(pai + (size_t)j * (size_t)C + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        const vint32m1_t vR = __riscv_vmv_v_x_i32m1((int32_t)R, vl);
        const vint32m1_t vother = __riscv_vsub_vv_i32m1(vR, vsum, vl);
        const vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vother, vl);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(0, vl), vl);
        cnt += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        i += (int)vl;
    }

    return cnt;
}
