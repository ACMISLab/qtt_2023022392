/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2849
 * Dataset record id: teacher::codenet_68baf4a7dcc3f3c4_simple_seed::grounded_direct_v1
 * sample_id: codenet_68baf4a7dcc3f3c4_simple_seed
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
void isso(const int *a, int *out, int n, int d) {
    int i = 0;
    while (i < n) {
        out[i] = (a[i] % d == 0);
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void isso(const int *a, int *out, int n, int d)
{
    if (d == 1 || d == -1) {
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + i), vone, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vr = __riscv_vrem_vx_i32m1(va, d, vl);
        vbool32_t m_eq0 = __riscv_vmseq_vx_i32m1_b32(vr, 0, vl);
        vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
        vout = __riscv_vadd_vx_i32m1_m(m_eq0, vout, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);
        i += (int)vl;
    }
}
