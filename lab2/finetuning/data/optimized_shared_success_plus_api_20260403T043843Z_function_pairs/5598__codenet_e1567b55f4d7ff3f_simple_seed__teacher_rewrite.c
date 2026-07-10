/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5598
 * Dataset record id: teacher::codenet_e1567b55f4d7ff3f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e1567b55f4d7ff3f_simple_seed
 * split: train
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
int bfs(int h, int w, int *d, int ah, int aw) {
    int n = h * w;
    for (int i = 0; i < n; i++) {
        d[i] = 1000000000;
    }
    d[ah * w + aw] = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs(int h, int w, int *d, int ah, int aw)
{
    int n = h * w;
    int32_t *p = (int32_t *)d;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)1000000000, vl);
        __riscv_vse32_v_i32m8(p + i, v, vl);
        i += (int)vl;
    }

    d[ah * w + aw] = 0;
    return 0;
}
