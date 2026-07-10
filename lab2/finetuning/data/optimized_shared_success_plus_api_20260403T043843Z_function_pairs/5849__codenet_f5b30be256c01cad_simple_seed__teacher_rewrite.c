/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5849
 * Dataset record id: teacher::codenet_f5b30be256c01cad_simple_seed::grounded_direct_v1
 * sample_id: codenet_f5b30be256c01cad_simple_seed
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
void hurui(int num, _Bool *restrict prime) {
    int limit = 2 * num;
    for (int i = 0; i <= limit; ++i) prime[i] = 1;
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i * i <= limit; ++i) {
        if (prime[i]) {
            for (int j = 2; i * j <= limit; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void hurui(int num, _Bool *restrict prime)
{
    int limit = 2 * num;

    if (limit >= 0) {
        int total = limit + 1;
        int i = 0;

        while (i < total && (((uintptr_t)(prime + i)) & 3u) != 0u) {
            prime[i] = 1;
            ++i;
        }

        int rem = total - i;
        int n32 = rem >> 2;
        if (n32 > 0) {
            int32_t *p32 = (int32_t *)(prime + i);
            int k = 0;
            while (k < n32) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n32 - k));
                vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)0x01010101, vl);
                __riscv_vse32_v_i32m1(p32 + k, v, vl);
                k += (int)vl;
            }
            i += (n32 << 2);
        }

        while (i < total) {
            prime[i] = 1;
            ++i;
        }
    }

    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i * i <= limit; ++i) {
        if (prime[i]) {
            int step = i;
            int j = i * i;
            for (; j <= limit; j += step) {
                prime[j] = 0;
            }
        }
    }
}
