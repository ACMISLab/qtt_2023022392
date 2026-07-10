/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0735
 * Dataset record id: teacher::codenet_0ce000ad74db9fa7_simple_seed::grounded_direct_v1
 * sample_id: codenet_0ce000ad74db9fa7_simple_seed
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
void init_simple(int *d, int max, int inf, int *pos) {
    for (int i = 0; i < max * max; ++i) {
        d[i] = inf;
    }
    *pos = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_simple(int *d, int max, int inf, int *pos)
{
    int n = max * max;
    if (n > 0) {
        int32_t *dst = (int32_t *)(void *)d;
        size_t i = 0;
        size_t nsize = (size_t)n;
        while (i < nsize) {
            size_t vl = __riscv_vsetvl_e32m1(nsize - i);
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += vl;
        }
    }
    *pos = 0;
}
