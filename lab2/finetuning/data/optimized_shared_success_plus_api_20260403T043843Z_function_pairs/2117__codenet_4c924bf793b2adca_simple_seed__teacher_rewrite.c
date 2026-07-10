/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2117
 * Dataset record id: teacher::codenet_4c924bf793b2adca_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c924bf793b2adca_simple_seed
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
void init(int d[12][12], int r[12], int inf) {
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) {
            d[i][j] = inf;
        }
        r[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(int d[12][12], int r[12], int inf)
{
    int32_t *dp = (int32_t *)&d[0][0];
    size_t remaining = 12u * 12u;
    size_t off = 0;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        __riscv_vse32_v_i32m1(dp + off, vinf, vl);
        off += vl;
        remaining -= vl;
    }

    int32_t *rp = (int32_t *)&r[0];
    remaining = 12;
    off = 0;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(rp + off, vzero, vl);
        off += vl;
        remaining -= vl;
    }
}
