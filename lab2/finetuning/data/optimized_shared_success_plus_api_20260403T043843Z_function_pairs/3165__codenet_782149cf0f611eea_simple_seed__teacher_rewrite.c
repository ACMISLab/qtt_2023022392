/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3165
 * Dataset record id: teacher::codenet_782149cf0f611eea_simple_seed::grounded_direct_v1
 * sample_id: codenet_782149cf0f611eea_simple_seed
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
int simple_seed(const int *restrict row0, const int *restrict row1, int n, int m, int x, int y) {
    int s1 = 0;
    int s2 = 0;
    for (int i = 0; i < n; ++i) {
        s1 += (i == x) ? row1[y] : row0[i];
    }
    for (int i = 0; i < m; ++i) {
        s2 += (i == y) ? row0[x] : row1[i];
    }
    return (s1 == s2) ? (row0[x] + row1[y]) : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict row0, const int *restrict row1, int n, int m, int x, int y)
{
    int have_row0x = (x >= 0 && x < n);
    int have_row1y = (y >= 0 && y < m);
    int row0x = 0;
    int row1y = 0;
    if (have_row0x) row0x = row0[x];
    if (have_row1y) row1y = row1[y];

    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    int s1 = 0;
    if (n > 0) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        size_t i = 0;
        for (; i + vlmax <= (size_t)n; i += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }
        if (i < (size_t)n) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)n - i);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row0 + i), vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        s1 = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    int s2 = 0;
    if (m > 0) {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        size_t i = 0;
        for (; i + vlmax <= (size_t)m; i += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row1 + i), vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }
        if (i < (size_t)m) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)m - i);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row1 + i), vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        s2 = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    if (have_row0x && have_row1y) {
        s1 += row1y - row0x;
        s2 += row0x - row1y;
        return (s1 == s2) ? (row0x + row1y) : 0;
    }

    return (s1 == s2) ? (row0x + row1y) : 0;
}
