/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5578
 * Dataset record id: teacher::codenet_df4a5762c4e92a0f_simple_seed::grounded_direct_v1
 * sample_id: codenet_df4a5762c4e92a0f_simple_seed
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
void mark_composites(int *p, int n) {
    p[1] = 1;
    for (int i = 2; i <= n; ++i) {
        if (!p[i]) {
            for (int j = i * 2; j <= n; j += i) {
                p[j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *p, int n)
{
    int32_t *p32 = (int32_t *)p;
    p32[1] = 1;

    for (int i = 2; i <= n; ++i) {
        if (!p32[i]) {
            int64_t j = (int64_t)i * 2;
            if (j > (int64_t)n) continue;

            while (j <= (int64_t)n) {
                size_t remaining = (size_t)(((int64_t)n - j) / (int64_t)i + 1);
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                long stride_bytes = (long)i * (long)sizeof(int32_t);
                __riscv_vsse32_v_i32m1(p32 + (long)j, stride_bytes, vone, vl);
                j += (int64_t)vl * (int64_t)i;
            }
        }
    }
}
