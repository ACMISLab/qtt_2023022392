/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6109
 * Dataset record id: teacher::codenet_72beb7ef331ac297_simple_seed::whitelist_strict_v1
 * sample_id: codenet_72beb7ef331ac297_simple_seed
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
void make(const int *a, const int *b, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        int bi = b[i];
        out[i] = ai * ai + bi * bi;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void make(const int *a, const int *b, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m2((size_t)(n - i));
        vint32m2_t va = __riscv_vle32_v_i32m2(a + i, vl);
        vint32m2_t vb = __riscv_vle32_v_i32m2(b + i, vl);
        vint32m2_t va2 = __riscv_vmul_vv_i32m2(va, va, vl);
        vint32m2_t vb2 = __riscv_vmul_vv_i32m2(vb, vb, vl);
        vint32m2_t vout = __riscv_vadd_vv_i32m2(va2, vb2, vl);
        __riscv_vse32_v_i32m2(out + i, vout, vl);
        i += (int)vl;
    }
}
