/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5571
 * Dataset record id: teacher::codenet_ded1fd58e97c6824_simple_seed::grounded_direct_v1
 * sample_id: codenet_ded1fd58e97c6824_simple_seed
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
void merge_min_pairs(int *A, const int *B, const int *C, int n) {
    for (int k = 0; k < n; ++k) {
        int b = B[k];
        int c = C[k];
        A[k] = (b <= c) ? b : c;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void merge_min_pairs(int *A, const int *B, const int *C, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(B + i), vl);
        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(C + i), vl);
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(vb, vc, vl);
        __riscv_vse32_v_i32m1((int32_t *)(A + i), vmin, vl);
        i += (int)vl;
    }
}
