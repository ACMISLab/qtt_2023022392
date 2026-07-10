/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1457
 * Dataset record id: teacher::codenet_34c49c5e80b99209_simple_seed::grounded_direct_v1
 * sample_id: codenet_34c49c5e80b99209_simple_seed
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
void reverse_and_add(const int *a, const int *b, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int r = n - 1 - i;
        out[i] = a[i] + b[r];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_and_add(const int *a, const int *b, int *out, int n)
{
    if (n <= 0) return;

    const int32_t *a32 = (const int32_t *)a;
    const int32_t *b32 = (const int32_t *)b;
    int32_t *out32 = (int32_t *)out;
    ptrdiff_t neg_byte_stride = -(ptrdiff_t)sizeof(int32_t);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int r0 = n - 1 - i;

        vint32m1_t va = __riscv_vle32_v_i32m1(a32 + i, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(b32 + r0, neg_byte_stride, vl);
        vint32m1_t vc = __riscv_vadd_vv_i32m1(va, vb, vl);
        __riscv_vse32_v_i32m1(out32 + i, vc, vl);

        i += (int)vl;
    }
}
