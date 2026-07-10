/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2090
 * Dataset record id: teacher::codenet_4b4d2c21ba5e63ce_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b4d2c21ba5e63ce_simple_seed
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
void f(const int *v, int *s, int n){
    for (int i = 0; i < n; ++i){
        s[i] = s[i] + v[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void f(const int *v, int *s, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vs = __riscv_vle32_v_i32m4((const int32_t *)(s + i), vl);
        vint32m4_t vv = __riscv_vle32_v_i32m4((const int32_t *)(v + i), vl);
        vint32m4_t vr = __riscv_vadd_vv_i32m4(vs, vv, vl);
        __riscv_vse32_v_i32m4((int32_t *)(s + i), vr, vl);
        i += (int)vl;
    }
}
