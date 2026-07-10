/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0797
 * Dataset record id: teacher::codenet_10cd1fe4fe682ddc_simple_seed::grounded_direct_v1
 * sample_id: codenet_10cd1fe4fe682ddc_simple_seed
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
int dfs(int start, int h, int w, int *t, const int *cx, const int *cy) {
    int n = h * w;
    int i;
    for (i = 0; i < n; i++) {
        t[i] = 1000000000;
    }
    int sx = cx[start];
    int sy = cy[start];
    int idx = sx * w + sy;
    if (idx >= 0 && idx < n) {
        t[idx] = 0;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dfs(int start, int h, int w, int *t, const int *cx, const int *cy) {
    int n = h * w;
    int i = 0;

    if (n > 0) {
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(1000000000, vl);
            __riscv_vse32_v_i32m1((int32_t *)(t + i), vfill, vl);
            i += (int)vl;
        }
    }

    int sx = cx[start];
    int sy = cy[start];
    int idx = sx * w + sy;
    if (idx >= 0 && idx < n) {
        t[idx] = 0;
    }
    return idx;
}
