/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1774
 * Dataset record id: teacher::codenet_3f789c4ecb11205f_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f789c4ecb11205f_simple_seed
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
void reset_distance(int *d, int n, int m, int inf)
{
    int i = 0;
    int total = n * m;
    while (i < total) {
        d[i] = inf;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reset_distance(int *d, int n, int m, int inf)
{
    int total = n * m;
    int i = 0;
    int32_t *dst = (int32_t *)d;
    const int32_t fill = (int32_t)inf;

    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(fill, vl);
        __riscv_vse32_v_i32m1(dst + i, v, vl);
        i += (int)vl;
    }
}
