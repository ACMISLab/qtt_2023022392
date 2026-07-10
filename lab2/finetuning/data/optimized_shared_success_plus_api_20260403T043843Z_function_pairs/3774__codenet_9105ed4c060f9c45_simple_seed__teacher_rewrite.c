/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3774
 * Dataset record id: teacher::codenet_9105ed4c060f9c45_simple_seed::grounded_direct_v1
 * sample_id: codenet_9105ed4c060f9c45_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int sieve_step(int n, int i, int *is_prime, int *prime, int p) {
    if (i <= n && is_prime[i] != 0) {
        prime[p] = i;
        p++;
        for (int j = i + i; j <= n; j += i) {
            is_prime[j] = 0;
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_step(int n, int i, int *is_prime, int *prime, int p)
{
    if (i <= n && is_prime[i] != 0) {
        prime[p] = i;
        p++;

        if (i == 1) {
            int j = 2;
            while (j <= n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j + 1));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(is_prime + j), vz, vl);
                j += (int)vl;
            }
        } else if (i > 1) {
            int j = i + i;
            if (j <= n) {
                size_t cnt = (size_t)((n - j) / i + 1);
                ptrdiff_t stride =
                    (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
                int *ptr = is_prime + j;
                while (cnt > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(cnt);
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)ptr, stride, vz, vl);
                    ptr += (ptrdiff_t)vl * i;
                    cnt -= vl;
                }
            }
        }
    }
    return p;
}
