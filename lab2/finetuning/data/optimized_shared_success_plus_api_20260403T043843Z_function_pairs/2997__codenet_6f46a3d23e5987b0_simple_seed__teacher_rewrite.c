/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2997
 * Dataset record id: teacher::codenet_6f46a3d23e5987b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_6f46a3d23e5987b0_simple_seed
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
void is_prime(int n, _Bool *restrict prime) {
    for (int i = 0; i <= n; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void is_prime(int n, _Bool *restrict prime)
{
    if (n >= 0) {
        size_t count = (size_t)n + 1u;
        size_t idx = 0;
        uint8_t *p = (uint8_t *)(void *)prime;

        while (idx < count) {
            size_t vl = __riscv_vsetvl_e8m8(count - idx);
            vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
            __riscv_vse8_v_u8m8(p + idx, v, vl);
            idx += vl;
        }
    }

    prime[0] = 0;
    prime[1] = 0;
}
