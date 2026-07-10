/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3070
 * Dataset record id: teacher::codenet_730e7ccda3473fce_simple_seed::grounded_direct_v1
 * sample_id: codenet_730e7ccda3473fce_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void fill_neg1(int *d, int h, int w) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        d[i] = -1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_neg1(int *d, int h, int w)
{
    int n = h * w;
    if (n <= 0) return;

    int32_t *ptr = (int32_t *)d;
    size_t remaining = (size_t)n;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(ptr, v, vl);
        ptr += vl;
        remaining -= vl;
    }
}
