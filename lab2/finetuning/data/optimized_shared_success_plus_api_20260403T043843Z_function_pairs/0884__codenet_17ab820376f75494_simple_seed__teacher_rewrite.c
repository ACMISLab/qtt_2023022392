/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0884
 * Dataset record id: teacher::codenet_17ab820376f75494_simple_seed::grounded_direct_v1
 * sample_id: codenet_17ab820376f75494_simple_seed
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
void mark_multiples_false(int *p, int max, int step) {
    if (max >= 0) p[0] = 0;
    if (max >= 1) p[1] = 0;
    if (step > 0) {
        for (int j = step + step; j <= max; j += step) {
            p[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_multiples_false(int *p, int max, int step)
{
    if (max >= 0) p[0] = 0;
    if (max >= 1) p[1] = 0;

    if (step > 0) {
        int j0 = step + step;
        if (j0 <= max) {
            int tmax = max / step;
            int count = tmax - 1; /* indices: (2*step) .. (tmax*step) */
            if (count > 0) {
                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
                int32_t *base = (int32_t *)p + j0;

                for (int i = 0; i < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
                    vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                    int32_t *cur = base + (ptrdiff_t)i * (ptrdiff_t)step;
                    __riscv_vsse32_v_i32m1(cur, byte_stride, vz, vl);
                    i += (int)vl;
                }
            }
        }
    }
}
