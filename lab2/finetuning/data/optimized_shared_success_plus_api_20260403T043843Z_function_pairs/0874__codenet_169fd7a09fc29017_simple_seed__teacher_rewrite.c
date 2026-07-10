/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0874
 * Dataset record id: teacher::codenet_169fd7a09fc29017_simple_seed::grounded_direct_v1
 * sample_id: codenet_169fd7a09fc29017_simple_seed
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
int count_bad_columns(const int *grid, int r, int c, int res) {
    int bad = 0;
    for (int j = 0; j < c; j++) {
        int col_bad = 0;
        for (int i = 0; i < r; i++) {
            if (grid[i * c + j] == 1) {
                col_bad++;
            }
        }
        bad += (col_bad < (r - col_bad)) ? col_bad : (r - col_bad);
        if (bad > res) {
            return bad;
        }
    }
    return bad;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_bad_columns(const int *grid, int r, int c, int res)
{
    int bad = 0;

    if (c <= 0) {
        return 0;
    }
    if (r <= 0) {
        for (int j = 0; j < c; ++j) {
            int col_bad = 0;
            int other = r - col_bad;
            bad += (col_bad < other) ? col_bad : other;
            if (bad > res) {
                return bad;
            }
        }
        return bad;
    }

    const ptrdiff_t stride = (ptrdiff_t)c * (ptrdiff_t)sizeof(int);
    for (int j = 0; j < c; ++j) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)r);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < r; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - i));
            const int *base = grid + (size_t)i * (size_t)c + (size_t)j;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            acc = __riscv_vadd_vx_i32m1_m(m, acc, 1, vl);
            i += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int col_bad = __riscv_vmv_x_s_i32m1_i32(red);
        int other = r - col_bad;
        bad += (col_bad < other) ? col_bad : other;
        if (bad > res) {
            return bad;
        }
    }

    return bad;
}
