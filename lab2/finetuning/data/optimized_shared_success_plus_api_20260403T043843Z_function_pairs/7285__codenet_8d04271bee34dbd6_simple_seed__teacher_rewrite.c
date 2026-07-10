/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7285
 * Dataset record id: teacher::codenet_8d04271bee34dbd6_simple_seed::grounded_direct_v1
 * sample_id: codenet_8d04271bee34dbd6_simple_seed
 * split: test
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
void simple_seed_move(int cols, int (*restrict cell)[cols], int *restrict pos_x, int *restrict pos_y, int x, const char *restrict S) {
    int step_x = (S[0] == 'E') ? 1 : 0;
    int step_y = (S[0] == 'S') ? 1 : 0;
    int base_x = *pos_x;
    int base_y = *pos_y;

    if ((step_x | step_y) == 0 || x <= 0) {
        return;
    }

    for (int i = 0; i < x; ++i) {
        cell[base_x + (i + 1) * step_x][base_y + (i + 1) * step_y] = 0;
    }

    *pos_x = base_x + x * step_x;
    *pos_y = base_y + x * step_y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_move(int cols, int (*restrict cell)[cols], int *restrict pos_x, int *restrict pos_y, int x, const char *restrict S)
{
    int step_x = (S[0] == 'E') ? 1 : 0;
    int step_y = (S[0] == 'S') ? 1 : 0;
    int base_x = *pos_x;
    int base_y = *pos_y;

    if ((step_x | step_y) == 0 || x <= 0) {
        return;
    }

    if (step_y) {
        int32_t *p = (int32_t *)&cell[base_x][base_y + 1];
        size_t n = (size_t)x;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, vz, vl);
            p += vl;
            n -= vl;
        }
    } else {
        int32_t *p = (int32_t *)&cell[base_x + 1][base_y];
        ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(cell[0][0]);
        size_t n = (size_t)x;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p, stride, vz, vl);
            p = (int32_t *)((char *)p + (ptrdiff_t)vl * stride);
            n -= vl;
        }
    }

    *pos_x = base_x + x * step_x;
    *pos_y = base_y + x * step_y;
}
