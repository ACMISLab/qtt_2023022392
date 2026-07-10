/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3469
 * Dataset record id: teacher::codenet_83b1fb4df3026c39_simple_seed::grounded_direct_v1
 * sample_id: codenet_83b1fb4df3026c39_simple_seed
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
void place_blue(int *a, const int *tmp, int c, int p) {
    for (int i = 0; i < p - 1; ++i) {
        a[c + i] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void place_blue(int *a, const int *tmp, int c, int p)
{
    int n = p - 1;
    if (n <= 0) return;

    int32_t *dst = (int32_t *)(a + c);
    const int32_t *src = (const int32_t *)tmp;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(src + i, vl);
        __riscv_vse32_v_i32m8(dst + i, v, vl);
        i += (int)vl;
    }
}
