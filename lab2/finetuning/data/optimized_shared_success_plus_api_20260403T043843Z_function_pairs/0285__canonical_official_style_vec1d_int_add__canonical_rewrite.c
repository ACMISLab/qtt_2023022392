/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0285
 * Dataset record id: canonical::official_style_vec1d_int_add
 * sample_id: canonical::official_style_vec1d_int_add
 * split: train
 * source: canonical_rewrite
 * source_origin: rvv-intrinsic-doc inspired add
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
void add_i32(const int *a, const int *b, int *out, int n)
{
    for (int i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void add_i32(const int *a, const int *b, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1(a + i, vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1(b + i, vl);
        vint32m1_t vc = __riscv_vadd_vv_i32m1(va, vb, vl);
        __riscv_vse32_v_i32m1(out + i, vc, vl);
        i += (int)vl;
    }
}
