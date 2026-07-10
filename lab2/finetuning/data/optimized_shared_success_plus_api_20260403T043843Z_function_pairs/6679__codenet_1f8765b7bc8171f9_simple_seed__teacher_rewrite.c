/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6679
 * Dataset record id: teacher::codenet_1f8765b7bc8171f9_simple_seed::grounded_direct_v1
 * sample_id: codenet_1f8765b7bc8171f9_simple_seed
 * split: val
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
int compute_ma(const int *senbei, int r, int c) {
    int ma = 0;
    for (int i = 0; i < c; i++) {
        int a = 0;
        for (int j = 0; j < r; j++) {
            a += senbei[j * c + i];
        }
        ma += (r - a > a) ? (r - a) : a;
    }
    return ma;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_ma(const int *senbei, int r, int c)
{
    int ma = 0;
    if (c <= 0) return 0;

    const int32_t *base = (const int32_t *)senbei;
    size_t stride = (size_t)c;

    for (size_t i = 0; i < (size_t)c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)c - i);
        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; j++) {
            const int32_t *rowp = base + (size_t)j * stride + i;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1((int32_t)r, vl);
        vint32m1_t vt = __riscv_vsub_vv_i32m1(vr, acc, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(acc, vt, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        ma += (int)__riscv_vmv_x_s_i32m1_i32(vsum);

        i += vl;
    }

    return ma;
}
