/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5851
 * Dataset record id: teacher::codenet_f5ce6d67cead1137_simple_seed::grounded_direct_v1
 * sample_id: codenet_f5ce6d67cead1137_simple_seed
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
int loop(int start, int end, int h, int w, int *map_second) {
    int n = h * w;
    for (int i = 0; i < n; ++i) {
        map_second[i] = 0;
    }
    while (start < end) {
        ++start;
    }
    return start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int loop(int start, int end, int h, int w, int *map_second)
{
    int n = h * w;

    if (n > 0) {
        size_t remaining = (size_t)n;
        int32_t *p = (int32_t *)map_second;

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, z, vl);
            p += vl;
            remaining -= vl;
        }
    }

    return (start < end) ? end : start;
}
