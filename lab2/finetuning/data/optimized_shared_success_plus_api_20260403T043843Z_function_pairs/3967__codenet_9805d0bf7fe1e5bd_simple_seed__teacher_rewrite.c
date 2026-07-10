/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3967
 * Dataset record id: teacher::codenet_9805d0bf7fe1e5bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_9805d0bf7fe1e5bd_simple_seed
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
void simple_seed(int *ans, const int *tmp, int b, int e) {
    for (int i = b; i < b + e; ++i) {
        ans[i - b] = ans[i];
    }
    for (int i = e; i < b + e; ++i) {
        ans[i] = tmp[i - e];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *ans, const int *tmp, int b, int e)
{
    int end = b + e;

    for (int i = b; i < end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(ans + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(ans + (i - b)), v, vl);
        i += (int)vl;
    }

    for (int i = e; i < end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + (i - e)), vl);
        __riscv_vse32_v_i32m1((int32_t *)(ans + i), v, vl);
        i += (int)vl;
    }
}
