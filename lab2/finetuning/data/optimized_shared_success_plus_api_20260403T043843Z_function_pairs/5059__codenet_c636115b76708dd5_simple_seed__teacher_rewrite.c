/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5059
 * Dataset record id: teacher::codenet_c636115b76708dd5_simple_seed::grounded_direct_v1
 * sample_id: codenet_c636115b76708dd5_simple_seed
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
void mark_composites(int *is_prime, int MAX) {
    int k = 2;
    if (is_prime == 0 || MAX < 2) {
        return;
    }
    do {
        if (is_prime[k]) {
            int i = k * k;
            while (i <= MAX) {
                is_prime[i] = 0;
                i += k;
            }
        }
        k++;
    } while (k * k <= MAX);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *is_prime, int MAX)
{
    if (is_prime == 0 || MAX < 2) {
        return;
    }

    int32_t *p = (int32_t *)is_prime;

    for (int k = 2; k <= MAX / k; ++k) {
        if (p[k]) {
            int i = k * k;
            ptrdiff_t stride_bytes = (ptrdiff_t)k * (ptrdiff_t)sizeof(int32_t);
            while (i <= MAX) {
                int remaining = (MAX - i) / k + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + i, stride_bytes, vz, vl);
                i += (int)(vl * (size_t)k);
            }
        }
    }
}
