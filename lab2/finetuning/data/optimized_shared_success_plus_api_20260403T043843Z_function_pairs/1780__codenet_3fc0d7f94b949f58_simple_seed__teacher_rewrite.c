/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1780
 * Dataset record id: teacher::codenet_3fc0d7f94b949f58_simple_seed::grounded_direct_v1
 * sample_id: codenet_3fc0d7f94b949f58_simple_seed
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
_Bool suffix_erase_int(int *restrict v, unsigned long *restrict n, unsigned long suf) {
    if (suf >= *n) {
        return 0;
    }
    for (unsigned long i = suf + 1; i < *n; ++i) {
        v[i - 1] = v[i];
    }
    --(*n);
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool suffix_erase_int(int *restrict v, unsigned long *restrict n, unsigned long suf)
{
    unsigned long len = *n;
    if (suf >= len) {
        return 0;
    }

    int32_t *dst = (int32_t *)(v + suf);
    const int32_t *src = (const int32_t *)(v + suf + 1);
    size_t count = (size_t)(len - (suf + 1));
    size_t j = 0;

    while (j < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - j);
        vint32m1_t x = __riscv_vle32_v_i32m1(src + j, vl);
        __riscv_vse32_v_i32m1(dst + j, x, vl);
        j += vl;
    }

    *n = len - 1;
    return 1;
}
