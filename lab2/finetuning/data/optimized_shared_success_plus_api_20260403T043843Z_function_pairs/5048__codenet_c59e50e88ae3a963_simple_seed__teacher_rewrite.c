/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5048
 * Dataset record id: teacher::codenet_c59e50e88ae3a963_simple_seed::grounded_direct_v1
 * sample_id: codenet_c59e50e88ae3a963_simple_seed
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
int move(int p, int w, int h, int inf, const int cheese[][2], int *count) {
    int i;
    int start;
    for (i = 0; i < w * h; ++i) {
        count[i] = inf;
    }
    start = cheese[p][0] * h + cheese[p][1];
    count[start] = 0;
    return start;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int move(int p, int w, int h, int inf, const int cheese[][2], int *count) {
    int n = w * h;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)(count + i), v, vl);
        i += (int)vl;
    }

    int start = cheese[p][0] * h + cheese[p][1];
    count[start] = 0;
    return start;
}
