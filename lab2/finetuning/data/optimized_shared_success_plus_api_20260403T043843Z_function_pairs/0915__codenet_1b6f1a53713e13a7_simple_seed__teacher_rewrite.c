/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0915
 * Dataset record id: teacher::codenet_1b6f1a53713e13a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b6f1a53713e13a7_simple_seed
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
void update_horizontal_run(int *restrict a, int width, int *restrict x, const int *restrict y, int i, char d) {
    if (d == 'E' || d == 'W') {
        int dir = (d == 'E') ? 1 : -1;
        int row_base = (*y) * width;
        int x0 = *x;
        for (int j = 1; j <= i; ++j) {
            a[row_base + x0 + dir * j] = 2;
        }
        *x = x0 + dir * i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_horizontal_run(int *restrict a, int width, int *restrict x, const int *restrict y, int i, char d)
{
    if (d == 'E' || d == 'W') {
        int dir = (d == 'E') ? 1 : -1;
        int row_base = (*y) * width;
        int x0 = *x;

        int n = i;
        if (n > 0) {
            int start = (dir == 1) ? (x0 + 1) : (x0 - n);
            int32_t *p = (int32_t *)(a + row_base + start);

            int off = 0;
            while (off < n) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(n - off));
                vint32m8_t v2 = __riscv_vmv_v_x_i32m8(2, vl);
                __riscv_vse32_v_i32m8(p + off, v2, vl);
                off += (int)vl;
            }
        }

        *x = x0 + dir * i;
    }
}
