/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0848
 * Dataset record id: teacher::codenet_1409516a6146e5b2_simple_seed::grounded_direct_v1
 * sample_id: codenet_1409516a6146e5b2_simple_seed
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
int simple_seed(int n, int m, const int *restrict tc, const int *restrict hc) {
    int i, j, t, h, ts = 0, hs = 0;
    int df, found;

    (void)j;
    (void)t;
    (void)h;

    for (i = 0; i < n; ++i) {
        ts += tc[i];
    }
    for (i = 0; i < m; ++i) {
        hs += hc[i];
    }

    df = ts - hs;
    if (df & 1) {
        found = 0;
    } else {
        found = 1;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, int m, const int *restrict tc, const int *restrict hc)
{
    int32_t ts = 0;
    int32_t hs = 0;

    if (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        int i = 0;
        for (; i + (int)vl <= n; i += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tc + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        (void)__riscv_vsetvl_e32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        ts = __riscv_vmv_x_s_i32m1_i32(red);

        for (; i < n; ++i) {
            ts += tc[i];
        }
    }

    if (m > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)m);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        int i = 0;
        for (; i + (int)vl <= m; i += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(hc + i), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        (void)__riscv_vsetvl_e32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        hs = __riscv_vmv_x_s_i32m1_i32(red);

        for (; i < m; ++i) {
            hs += hc[i];
        }
    }

    return (((ts - hs) & 1) != 0) ? 0 : 1;
}
