/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3365
 * Dataset record id: teacher::codenet_801bbc834e4956e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_801bbc834e4956e8_simple_seed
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
void compute_a_next(const int *b, int *a, int n) {
    for (int i = 0; i < n; ++i) {
        a[i] = b[i] - b[n - 1 - i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_a_next(const int *b, int *a, int n)
{
    if (n <= 0) return;

    {
        uintptr_t b0 = (uintptr_t)b;
        uintptr_t a0 = (uintptr_t)a;
        size_t bytes = (size_t)n * sizeof(int);
        if ((a0 < b0 + (uintptr_t)bytes) && (b0 < a0 + (uintptr_t)bytes)) {
            for (int i = 0; i < n; ++i) {
                a[i] = b[i] - b[n - 1 - i];
            }
            return;
        }
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v_fwd = __riscv_vle32_v_i32m1((const int32_t *)(b + i), vl);
        const int32_t *rev_base = (const int32_t *)(b + (n - 1 - i));
        vint32m1_t v_rev =
            __riscv_vlse32_v_i32m1(rev_base, -(ptrdiff_t)sizeof(int32_t), vl);
        vint32m1_t v_out = __riscv_vsub_vv_i32m1(v_fwd, v_rev, vl);
        __riscv_vse32_v_i32m1((int32_t *)(a + i), v_out, vl);
        i += (int)vl;
    }
}
