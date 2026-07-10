/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7087
 * Dataset record id: teacher::codenet_c91c6e2e56857740_simple_seed::grounded_direct_v1
 * sample_id: codenet_c91c6e2e56857740_simple_seed
 * split: val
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
int clear_segment_and_score(int *row, int j, int len, int ok, int temp) {
    int end = j + len;
    int mask = ok ? 0 : 1;
    for (int k = j; k < end; ++k) {
        int v = row[k];
        row[k] = v * mask;
    }
    return ok * temp * len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_segment_and_score(int *row, int j, int len, int ok, int temp)
{
    if (!ok) {
        return 0;
    }

    int end = j + len;

    for (int k = j; k < end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - k));
        vint32m1_t v = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(row + k), v, vl);
        k += (int)vl;
    }

    return ok * temp * len;
}
