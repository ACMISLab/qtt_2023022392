/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1908
 * Dataset record id: teacher::codenet_44469cbd267b83c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_44469cbd267b83c5_simple_seed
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
void make_prime(unsigned char *primes, int n) {
    if (n <= 0) return;
    primes[0] = 1;
    if (n <= 1) return;
    primes[1] = 1;
    for (int i = 2; i * i < n; ++i) {
        if (!primes[i]) {
            for (int j = i * 2; j < n; j += i) {
                primes[j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void make_prime(unsigned char *primes, int n)
{
    if (n <= 0) return;
    primes[0] = 1;
    if (n <= 1) return;
    primes[1] = 1;

    for (int i = 2; i * i < n; ++i) {
        if (!primes[i]) {
            int j = i * 2;
            while (j < n) {
                int remaining = n - j;
                int count = (remaining + i - 1) / i;
                size_t vl = __riscv_vsetvl_e8m1((size_t)count);

                vuint32m4_t v_id = __riscv_vid_v_u32m4(vl);
                vuint32m4_t v_off = __riscv_vmul_vx_u32m4(v_id, (uint32_t)i, vl);
                vuint32m4_t v_idx = __riscv_vadd_vx_u32m4(v_off, (uint32_t)j, vl);

                vuint8m1_t v_one = __riscv_vmv_v_x_u8m1(1, vl);
                __riscv_vsoxei32_v_u8m1((uint8_t *)primes, v_idx, v_one, vl);

                j += (int)(vl * (size_t)i);
            }
        }
    }
}
