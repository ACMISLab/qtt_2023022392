/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5914
 * Dataset record id: teacher::codenet_fbc3b5640e06e4e1_simple_seed::grounded_direct_v1
 * sample_id: codenet_fbc3b5640e06e4e1_simple_seed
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
int count_equal_run5(const int (*restrict grid)[5], int i, int j, int cnt) {
    int val = grid[i][j];
    ++j;
    while (j < 5 && grid[i][j] == val) {
        ++cnt;
        ++j;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_equal_run5(const int (*restrict grid)[5], int i, int j, int cnt)
{
    int32_t val = (int32_t)grid[i][j];
    int jj = j + 1;
    if (jj >= 5) return cnt;

    const int32_t *row = (const int32_t *)&grid[i][0];
    size_t remaining = (size_t)(5 - jj);

    size_t vl = __riscv_vsetvl_e32m1(remaining);
    vint32m1_t v = __riscv_vle32_v_i32m1(row + jj, vl);
    vbool32_t m_mis = __riscv_vmsne_vx_i32m1_b32(v, val, vl);

    long first_mis = __riscv_vfirst_m_b32(m_mis, vl);
    if (first_mis < 0) {
        return cnt + (int)remaining;
    }
    return cnt + (int)first_mis;
}
