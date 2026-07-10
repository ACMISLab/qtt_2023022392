/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4740
 * Dataset record id: teacher::codenet_b85491fea3fe1fcb_simple_seed::grounded_direct_v1
 * sample_id: codenet_b85491fea3fe1fcb_simple_seed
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
void mark_composites(int *restrict prime, int max) {
    if (max >= 0) prime[0] = 1;
    if (max >= 1) prime[1] = 1;

    for (int i = 2; i <= max; ++i) {
        for (int j = 2; j * i <= max; ++j) {
            const int idx = i * j;
            prime[idx] = prime[i] ? prime[idx] : 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *restrict prime, int max)
{
    if (max >= 0) prime[0] = 1;
    if (max >= 1) prime[1] = 1;

    for (int i = 2; i <= max; ++i) {
        if (prime[i]) continue;

        int limit = max / i;
        if (limit < 2) continue;

        int count = limit - 1; /* j = 2..limit */
        int32_t *base = (int32_t *)(void *)(prime + (i * 2));
        ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(count - k));
            vint32m8_t ones = __riscv_vmv_v_x_i32m8(1, vl);
            __riscv_vsse32_v_i32m8(base + (ptrdiff_t)k * (ptrdiff_t)i, stride, ones, vl);
            k += (int)vl;
        }
    }
}
