/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4813
 * Dataset record id: teacher::codenet_bb9270b67890d577_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb9270b67890d577_simple_seed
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
void simple_seed_transform(int r, int c, const int field[r][c], int _field[r][c], unsigned int x) {
    for (int i = 0; i < r; i++) {
        if (x & 1u) {
            for (int j = 0; j < c; j++)
                _field[i][j] = -field[i][j];
        } else {
            for (int j = 0; j < c; j++)
                _field[i][j] = field[i][j];
        }
        x >>= 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_transform(int r, int c, const int field[r][c], int _field[r][c], unsigned int x)
{
    unsigned int xi = x;
    for (int i = 0; i < r; i++) {
        const int32_t *src = (const int32_t *)field[i];
        int32_t *dst = (int32_t *)_field[i];

        int j = 0;
        if (xi & 1u) {
            while (j < c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + j, vl);
                v = __riscv_vmul_vx_i32m1(v, (int32_t)-1, vl);
                __riscv_vse32_v_i32m1(dst + j, v, vl);
                j += (int)vl;
            }
        } else {
            while (j < c) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
                vint32m1_t v = __riscv_vle32_v_i32m1(src + j, vl);
                __riscv_vse32_v_i32m1(dst + j, v, vl);
                j += (int)vl;
            }
        }

        xi >>= 1;
    }
}
