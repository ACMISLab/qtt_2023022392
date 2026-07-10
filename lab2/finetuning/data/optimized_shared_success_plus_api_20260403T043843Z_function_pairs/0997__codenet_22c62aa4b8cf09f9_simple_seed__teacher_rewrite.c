/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0997
 * Dataset record id: teacher::codenet_22c62aa4b8cf09f9_simple_seed::grounded_direct_v1
 * sample_id: codenet_22c62aa4b8cf09f9_simple_seed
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
void init_simple_flags(int *a, int n) {
    for (int i = 0; i < n; ++i) {
        a[i] = i % 2;
    }
    if (n > 1) {
        a[1] = 1;
    }
    if (n > 2) {
        a[2] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_simple_flags(int *a, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
        idx = __riscv_vadd_vx_u32m1(idx, (uint32_t)i, vl);
        idx = __riscv_vand_vx_u32m1(idx, 1u, vl);
        __riscv_vse32_v_u32m1((uint32_t *)a + i, idx, vl);

        i += (int)vl;
    }

    if (n > 1) {
        a[1] = 1;
    }
    if (n > 2) {
        a[2] = 1;
    }
}
