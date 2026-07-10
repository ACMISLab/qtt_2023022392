/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2159
 * Dataset record id: teacher::codenet_4e44d657a367b7ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e44d657a367b7ee_simple_seed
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
void update_map(int n, int m, int flip_row, const int map[n + 1][m + 1], int newmap[n + 1][m + 1]) {
    for (int i = 1; i <= n; i++) {
        if (i == flip_row) {
            for (int j = 1; j <= m; j++) {
                newmap[i][j] = (map[i][j] + 1) % 2;
            }
        } else {
            for (int j = 1; j <= m; j++) {
                newmap[i][j] = map[i][j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_map(int n, int m, int flip_row, const int map[n + 1][m + 1], int newmap[n + 1][m + 1])
{
    for (int i = 1; i <= n; i++) {
        if (i == flip_row) {
            int j = 1;
            while (j <= m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j + 1));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&map[i][j], vl);
                vint32m1_t y = __riscv_vadd_vx_i32m1(v, 1, vl);
                vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(y, 0, vl);
                vint32m1_t yb = __riscv_vadd_vx_i32m1_mu(neg, y, y, 1, vl);
                vint32m1_t q = __riscv_vsra_vx_i32m1(yb, 1, vl);
                vint32m1_t q2 = __riscv_vsll_vx_i32m1(q, 1, vl);
                vint32m1_t r = __riscv_vsub_vv_i32m1(y, q2, vl);
                __riscv_vse32_v_i32m1((int32_t *)&newmap[i][j], r, vl);
                j += (int)vl;
            }
        } else {
            int j = 1;
            while (j <= m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j + 1));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&map[i][j], vl);
                __riscv_vse32_v_i32m1((int32_t *)&newmap[i][j], v, vl);
                j += (int)vl;
            }
        }
    }
}
