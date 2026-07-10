/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7177
 * Dataset record id: teacher::codenet_3d8490d5c354963d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3d8490d5c354963d_simple_seed
 * split: val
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
int column_majority_sum(int R, int C, const int G[R][C]) {
    int ans = 0;
    for (int x = 0; x < C; x++) {
        int b = 0, w = 0;
        for (int y = 0; y < R; y++) {
            if (G[y][x]) {
                b++;
            } else {
                w++;
            }
        }
        ans += (b > w) ? b : w;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(int R, int C, const int G[R][C])
{
    if (R <= 0 || C <= 0) {
        return 0;
    }

    int ans = 0;
    for (int x = 0; x < C;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - x));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int y = 0; y < R; ++y) {
            const int32_t *row = (const int32_t *)(const void *)G[y];
            vint32m1_t v = __riscv_vle32_v_i32m1(row + x, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vint32m1_t inc = __riscv_vmv_v_x_i32m1(0, vl);
            inc = __riscv_vadd_vx_i32m1_m(nz, inc, 1, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);
        }

        vint32m1_t vR = __riscv_vmv_v_x_i32m1(R, vl);
        vint32m1_t vw = __riscv_vsub_vv_i32m1(vR, vacc, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vacc, vw, vl);

        vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vmax, zero, vl);
        ans += __riscv_vmv_x_s_i32m1_i32(red);

        x += (int)vl;
    }

    return ans;
}
