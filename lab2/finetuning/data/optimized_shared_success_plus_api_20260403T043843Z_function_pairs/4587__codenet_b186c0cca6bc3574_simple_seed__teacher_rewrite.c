/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4587
 * Dataset record id: teacher::codenet_b186c0cca6bc3574_simple_seed::grounded_direct_v1
 * sample_id: codenet_b186c0cca6bc3574_simple_seed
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
void update_cpy(int r, int c, const int a[r + 1][c + 1], int cpy[r + 1][c + 1], const int flag[r + 1]) {
    for (int i = 1; i <= r; ++i) {
        for (int j = 1; j <= c; ++j) {
            cpy[i][j] = (flag[i] == 1) ? ((a[i][j] == 0) ? 1 : 0) : a[i][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_cpy(int r, int c, const int a[r + 1][c + 1], int cpy[r + 1][c + 1], const int flag[r + 1])
{
    for (int i = 1; i <= r; ++i) {
        if (flag[i] == 1) {
            int j = 1;
            while (j <= c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j + 1));
                vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)&a[i][j], vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(va, 0, vl);
                vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(v0, v1, m, vl);
                __riscv_vse32_v_i32m1((int32_t *)&cpy[i][j], vout, vl);
                j += (int)vl;
            }
        } else {
            int j = 1;
            while (j <= c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j + 1));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&a[i][j], vl);
                __riscv_vse32_v_i32m1((int32_t *)&cpy[i][j], v, vl);
                j += (int)vl;
            }
        }
    }
}
