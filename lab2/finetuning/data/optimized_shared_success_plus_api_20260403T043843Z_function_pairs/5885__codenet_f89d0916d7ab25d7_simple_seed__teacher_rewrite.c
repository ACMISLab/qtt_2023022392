/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5885
 * Dataset record id: teacher::codenet_f89d0916d7ab25d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_f89d0916d7ab25d7_simple_seed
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
void mark_composites(int n, int *restrict prime) {
    for (int i = 2; (long long)i * i < n; ++i) {
        if (prime[i]) {
            for (int j = 0; i * (j + 2) < n; ++j) {
                prime[i * (j + 2)] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int n, int *restrict prime)
{
    for (int i = 2; (long long)i * (long long)i < (long long)n; ++i) {
        if (prime[i]) {
            int start = i + i;
            if (start >= n) continue;

            size_t remaining =
                (size_t)(((long long)n - (long long)start + (long long)i - 1LL) /
                         (long long)i);
            size_t idx = 0;
            long stride_bytes = (long)i * (long)sizeof(int32_t);
            int32_t *base0 = (int32_t *)(prime + start);

            while (idx < remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining - idx);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t *base = base0 + idx * (size_t)i;
                __riscv_vsse32_v_i32m1(base, stride_bytes, vz, vl);
                idx += vl;
            }
        }
    }
}
