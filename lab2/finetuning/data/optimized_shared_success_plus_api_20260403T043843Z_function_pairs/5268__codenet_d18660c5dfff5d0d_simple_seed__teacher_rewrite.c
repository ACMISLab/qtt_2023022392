/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5268
 * Dataset record id: teacher::codenet_d18660c5dfff5d0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_d18660c5dfff5d0d_simple_seed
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
int simple_seed(int n, _Bool *restrict is_prime, int *restrict prime)
{
    int p = 0;
    for (int i = 2; i <= 2 * n; ++i) {
        if (is_prime[i]) {
            if (n < i && i <= 2 * n) {
                prime[p++] = i;
            }
            for (int j = 2 * i; j <= 2 * n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int n, _Bool *restrict is_prime, int *restrict prime)
{
    int p = 0;
    int limit = 2 * n;

    for (int i = 2; i <= limit; ++i) {
        if (is_prime[i]) {
            if (n < i) {
                prime[p++] = i;
            }

            int j = i + i;
            if (j <= limit) {
                unsigned char *ptr = (unsigned char *)is_prime + j;
                int remaining = (limit - j) / i + 1;
                ptrdiff_t byte_stride = (ptrdiff_t)i;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                    vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(ptr, byte_stride, vz, vl);
                    ptr += (ptrdiff_t)vl * byte_stride;
                    remaining -= (int)vl;
                }
            }
        }
    }

    return p;
}
