/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5824
 * Dataset record id: teacher::codenet_f3d5e9e2a6b727cc_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3d5e9e2a6b727cc_simple_seed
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
void simple_seed(int *s, int *temp, int n, int p, int c) {
    int j;
    for (j = 0; j <= n; ++j) {
        temp[j] = s[j];
    }
    for (j = 0; j < p; ++j) {
        s[n - p - c + j + 2] = temp[n - p + j + 2];
    }
    for (j = 0; j < c; ++j) {
        s[n - c + 1 + j] = temp[n - p - c + j + 2];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *s, int *temp, int n, int p, int c) {
    int len1 = n + 1;

    for (int i = 0; i < len1; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len1 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(s + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(temp + i), v, vl);
        i += (int)vl;
    }

    int dst2_base = n - p - c + 2;
    int src2_base = n - p + 2;
    for (int i = 0; i < p; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(p - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temp + src2_base + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(s + dst2_base + i), v, vl);
        i += (int)vl;
    }

    int dst3_base = n - c + 1;
    int src3_base = n - p - c + 2;
    for (int i = 0; i < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(temp + src3_base + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(s + dst3_base + i), v, vl);
        i += (int)vl;
    }
}
