/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5512
 * Dataset record id: teacher::codenet_db0e569f24084dc7_simple_seed::grounded_direct_v1
 * sample_id: codenet_db0e569f24084dc7_simple_seed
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
void f(int max, _Bool *restrict p) {
    for (int i = 0; i < max; ++i) {
        p[i] = (_Bool)(i > 1);
    }
    for (int i = 2; (long long)i * (long long)i <= (long long)max; ++i) {
        if (p[i]) {
            for (long long j = (long long)i * (long long)i; j < max; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void f(int max, _Bool *restrict p)
{
    if (max <= 0) {
        return;
    }

    int idx = 0;
    while (idx < max) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max - idx));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)p + idx, vone, vl);
        idx += (int)vl;
    }
    p[0] = 0;
    if (max > 1) {
        p[1] = 0;
    }

    for (int i = 2; (long long)i * (long long)i <= (long long)max; ++i) {
        if (p[i]) {
            long long j = (long long)i * (long long)i;
            const long long last = (long long)max - 1;
            if (j > last) {
                continue;
            }
            ptrdiff_t stride_b = (ptrdiff_t)i;
            long long remaining = (last - j) / (long long)i + 1;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)p + j, stride_b, vz, vl);

                j += (long long)vl * (long long)i;
                remaining -= (long long)vl;
            }
        }
    }
}
