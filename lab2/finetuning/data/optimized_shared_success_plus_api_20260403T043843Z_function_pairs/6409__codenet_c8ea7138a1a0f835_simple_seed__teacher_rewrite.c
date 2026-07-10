/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6409
 * Dataset record id: teacher::codenet_c8ea7138a1a0f835_simple_seed::skeleton_first_v1
 * sample_id: codenet_c8ea7138a1a0f835_simple_seed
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
int evaluate_grid_badness(const int *grid, int r, int c, int res) {
    int bad = 0, col_bad = 0;
    for (int j = 0; j < c; j++) {
        col_bad = 0;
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
int evaluate_grid_badness(const int *grid, int r, int c, int res)
{
    int bad = 0;
    const ptrdiff_t stride_bytes = (ptrdiff_t)c * (ptrdiff_t)sizeof(int32_t);

    for (int j = 0; j < c; ++j) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 0;
        while (i < r) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r - i));
            const int32_t *base = (const int32_t *)(const void *)(grid + (size_t)i * (size_t)c + (size_t)j);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

            vbool32_t m_one = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(ones, 0, m_one, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vlmax);
        int32_t tmp[1];
        __riscv_vse32_v_i32m1(tmp, red, (size_t)1);

        int col_bad = (int)tmp[0];
        int other = r - col_bad;
        bad += (col_bad < other) ? col_bad : other;
        if (bad > res) {
            return bad;
        }
    }

    return bad;
}
