/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4926
 * Dataset record id: teacher::codenet_c0b21ebf7895ef72_simple_seed::grounded_direct_v1
 * sample_id: codenet_c0b21ebf7895ef72_simple_seed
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
void sub(int a[], int b[], int c[], int n) {
    for (int i = 0; i < n; ++i) {
        c[i] = a[i];
    }
    for (int i = n - 1; i > 0; --i) {
        c[i] = c[i] - b[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sub(int a[], int b[], int c[], int n)
{
    if (n <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(c + i), va, vl);
        i += (int)vl;
    }

    for (int i = n - 1; i > 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)i);
        int start = i - (int)vl + 1;
        vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)(c + start), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + start), vl);
        vint32m1_t vr = __riscv_vsub_vv_i32m1(vc, vb, vl);
        __riscv_vse32_v_i32m1((int32_t *)(c + start), vr, vl);
        i -= (int)vl;
    }
}
