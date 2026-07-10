/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6943
 * Dataset record id: teacher::codenet_89c2cb27c5266771_simple_seed::grounded_direct_v1
 * sample_id: codenet_89c2cb27c5266771_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void init_distance_seed(int *d, int h, int w, int sx, int sy) {
    int i;
    int total = h * w;
    for (i = 0; i < total; ++i) {
        d[i] = 1000000000;
    }
    d[sx * w + sy] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_distance_seed(int *d, int h, int w, int sx, int sy) {
    int total = h * w;
    if (total > 0) {
        int32_t *p = (int32_t *)d;
        size_t remaining = (size_t)total;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t v = __riscv_vmv_v_x_i32m8(1000000000, vl);
            __riscv_vse32_v_i32m8(p, v, vl);
            p += vl;
            remaining -= vl;
        }
    }
    d[sx * w + sy] = 0;
}
