/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6674
 * Dataset record id: teacher::codenet_1b4f0ab40f1933fe_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b4f0ab40f1933fe_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int flip_rows(int r, int c, const unsigned char *flip_pattern, unsigned char *grid, int *col_on, int *row_on) {
    int cur_on = 0;
    for (int i = 0; i < r; ++i) {
        cur_on += row_on[i];
    }
    for (int i = 0; i < r; ++i) {
        if (flip_pattern[i]) {
            for (int j = 0; j < c; ++j) {
                int idx = i * c + j;
                grid[idx] = (unsigned char)!grid[idx];
                col_on[j] += grid[idx] ? 1 : -1;
            }
            row_on[i] = c - row_on[i];
            cur_on += 2 * row_on[i] - c;
        }
    }
    return cur_on;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int flip_rows(int r, int c, const unsigned char *flip_pattern, unsigned char *grid, int *col_on, int *row_on)
{
    int cur_on = 0;

    if (r > 0) {
        const size_t n = (size_t)r;
        size_t i = 0;

        const size_t vlmax = __riscv_vsetvl_e32m1(n);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (; i + vlmax <= n; i += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(row_on + i), vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
        }

        const size_t rem = n - i;
        if (rem) {
            const size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int *)(row_on + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        cur_on = __riscv_vmv_x_s_i32m1_i32(red);
    }

    for (int i = 0; i < r; ++i) {
        if (flip_pattern[i]) {
            unsigned char *row = grid + (size_t)i * (size_t)c;

            for (int j = 0; j < c; ) {
                const size_t vl = __riscv_vsetvl_e8m1((size_t)(c - j));

                vuint8m1_t oldv = __riscv_vle8_v_u8m1((const unsigned char *)(row + j), vl);
                vbool8_t is_zero = __riscv_vmseq_vx_u8m1_b8(oldv, 0, vl);

                vuint8m1_t newv = __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, is_zero, vl);
                __riscv_vse8_v_u8m1((unsigned char *)(row + j), newv, vl);

                vint8m1_t delta8 = __riscv_vmerge_vxm_i8m1(__riscv_vmv_v_x_i8m1(-1, vl), 1, is_zero, vl);
                vint32m4_t delta32 = __riscv_vsext_vf4_i32m4(delta8, vl);

                vint32m4_t colv = __riscv_vle32_v_i32m4((const int *)(col_on + j), vl);
                colv = __riscv_vadd_vv_i32m4(colv, delta32, vl);
                __riscv_vse32_v_i32m4((int *)(col_on + j), colv, vl);

                j += (int)vl;
            }

            row_on[i] = c - row_on[i];
            cur_on += 2 * row_on[i] - c;
        }
    }

    return cur_on;
}
