/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5001
 * Dataset record id: teacher::codenet_c3df0fe5f26d3c53_simple_seed::grounded_direct_v1
 * sample_id: codenet_c3df0fe5f26d3c53_simple_seed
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
void simple_seed(const int *restrict x, int *restrict b, int n) {
    int ren = 0;
    for (int i = 0; i < n; ++i) {
        if (x[i] != 0) {
            ren++;
        } else if (ren > 0) {
            int start = i - ren;
            int end = i + 2;
            if (start < 0) start = 0;
            if (end > n) end = n;
            for (int j = start; j < end; ++j) {
                b[j] = 0;
            }
            ren = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict x, int *restrict b, int n)
{
    if (n <= 0) return;

    int ren = 0;
    for (int i = 0; i < n; ++i) {
        if (x[i] != 0) {
            ren++;
        } else if (ren > 0) {
            int start = i - ren;
            int end = i + 2;
            if (end > n) end = n;

            for (int j = start; j < end; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - j));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(b + j), vz, vl);
                j += (int)vl;
            }
            ren = 0;
        }
    }
}
