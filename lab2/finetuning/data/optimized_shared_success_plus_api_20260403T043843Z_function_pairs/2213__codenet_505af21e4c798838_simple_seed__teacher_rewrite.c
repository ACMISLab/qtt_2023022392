/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2213
 * Dataset record id: teacher::codenet_505af21e4c798838_simple_seed::grounded_direct_v1
 * sample_id: codenet_505af21e4c798838_simple_seed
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
void dfs(int k, int R, int C, const int *maze, int *ans) {
    if (k == C) {
        int result = 0;
        for (int i = 0; i < R; i++) {
            int upnum = 0;
            for (int j = 0; j < C; j++) {
                if (maze[j * R + i]) {
                    upnum++;
                }
            }
            int other = C - upnum;
            result += (upnum > other) ? upnum : other;
        }
        if (result > *ans) {
            *ans = result;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs(int k, int R, int C, const int *maze, int *ans)
{
    if (k != C) {
        return;
    }

    int result = 0;
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);

    for (int i = 0; i < R; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(R - i));
        vint32m1_t up = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < C; ++j) {
            const int32_t *base = (const int32_t *)(maze + (size_t)j * (size_t)R + (size_t)i);
            vint32m1_t v = __riscv_vle32_v_i32m1(base, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            up = __riscv_vadd_vx_i32m1_m(mnz, up, 1, vl);
        }

        vint32m1_t other = __riscv_vrsub_vx_i32m1(up, C, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(up, other, vl);
        vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(vmax, vzero64, vl);
        result += (int)__riscv_vmv_x_s_i64m1_i64(red);

        i += (int)vl;
    }

    if (result > *ans) {
        *ans = result;
    }
}
