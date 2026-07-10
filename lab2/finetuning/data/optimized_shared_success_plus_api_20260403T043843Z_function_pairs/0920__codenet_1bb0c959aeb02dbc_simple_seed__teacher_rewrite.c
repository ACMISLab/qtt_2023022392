/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0920
 * Dataset record id: teacher::codenet_1bb0c959aeb02dbc_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bb0c959aeb02dbc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int solve(int sum, const int *up, int R) {
    int ret = sum;
    for (int i = 1; i < (1 << R); ++i) {
        int ts = sum;
        for (int j = 0; j < R; ++j) {
            if (i & (1 << j)) {
                ts += up[j];
            }
        }
        if (ts > ret) {
            ret = ts;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int sum, const int *up, int R)
{
    int ret = sum;
    if (R <= 0) {
        return ret;
    }

    const int32_t *up32 = (const int32_t *)(const void *)up;
    size_t vl = __riscv_vsetvl_e32m1((size_t)R);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int j = 0;
    for (; j + (int)vl <= R; j += (int)vl) {
        vint32m1_t v = __riscv_vle32_v_i32m1(up32 + j, vl);
        v = __riscv_vmax_vx_i32m1(v, 0, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int32_t sum_pos = 0;
    __riscv_vse32_v_i32m1(&sum_pos, vred, 1);

    for (; j < R; ++j) {
        int32_t v = up32[j];
        if (v > 0) {
            sum_pos += v;
        }
    }

    ret += (int)sum_pos;
    return ret;
}
