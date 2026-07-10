/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2813
 * Dataset record id: teacher::codenet_67787f70ef1ccb93_simple_seed::grounded_direct_v1
 * sample_id: codenet_67787f70ef1ccb93_simple_seed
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
void mark_composites(_Bool *p, int M) {
    if (M > 0) p[0] = 0;
    if (M > 1) p[1] = 0;
    for (int i = 2; i < M; i++) {
        if (p[i]) {
            for (int j = 2; i * j < M; j++) {
                p[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(_Bool *p, int M)
{
    if (M > 0) p[0] = 0;
    if (M > 1) p[1] = 0;

    for (int i = 2; i < M; i++) {
        if (p[i]) {
            int64_t k = (int64_t)i * 2;
            ptrdiff_t stride = (ptrdiff_t)i;
            while (k < (int64_t)M) {
                int64_t remaining = (((int64_t)M - 1) - k) / (int64_t)i + 1;
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)p + k, stride, vzero, vl);
                k += (int64_t)i * (int64_t)vl;
            }
        }
    }
}
