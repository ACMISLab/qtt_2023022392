/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5950
 * Dataset record id: teacher::codenet_feed939b524754bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_feed939b524754bd_simple_seed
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
int collect_primes_and_mark_composites(int n, unsigned char *restrict res, int *restrict prim) {
    int prim_count = 0;
    for (int i = 2; i <= n; ++i) {
        if (res[i]) {
            prim[prim_count++] = i;
            int k = 2;
            while (i * k <= n) {
                res[i * k] = 0;
                ++k;
            }
        }
    }
    return prim_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_and_mark_composites(int n, unsigned char *restrict res, int *restrict prim)
{
    int prim_count = 0;
    if (n < 2) return 0;

    for (int i = 2; i <= n; ++i) {
        if (res[i]) {
            prim[prim_count++] = i;
            int k_max = n / i;
            if (k_max >= 2) {
                unsigned char *p = res + (size_t)i * 2;
                ptrdiff_t stride = (ptrdiff_t)i;
                size_t remaining = (size_t)(k_max - 1);
                while (remaining) {
                    size_t vl = __riscv_vsetvl_e8m8(remaining);
                    vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
                    __riscv_vsse8_v_u8m8(p, stride, vz, vl);
                    p += (ptrdiff_t)vl * stride;
                    remaining -= vl;
                }
            }
        }
    }

    return prim_count;
}
