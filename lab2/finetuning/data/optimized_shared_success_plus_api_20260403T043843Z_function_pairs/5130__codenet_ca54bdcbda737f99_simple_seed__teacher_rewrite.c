/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5130
 * Dataset record id: teacher::codenet_ca54bdcbda737f99_simple_seed::grounded_direct_v1
 * sample_id: codenet_ca54bdcbda737f99_simple_seed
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
void isso(const long long int *arr, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        long long int v = arr[i];
        int is_prime = (v > 1);
        is_prime = is_prime && ((v % 2) != 0 || v == 2);
        is_prime = is_prime && ((v % 3) != 0 || v == 3);
        out[i] = is_prime;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void isso(const long long int *arr, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vint64m1_t vv = __riscv_vle64_v_i64m1((const int64_t *)(arr + i), vl);

        vbool64_t m_gt1 = __riscv_vmsgt_vx_i64m1_b64(vv, 1, vl);

        vint64m1_t vand1 = __riscv_vand_vx_i64m1(vv, 1, vl);
        vbool64_t m_odd = __riscv_vmsne_vx_i64m1_b64(vand1, 0, vl);
        vbool64_t m_eq2 = __riscv_vmseq_vx_i64m1_b64(vv, 2, vl);
        vbool64_t m_cond2 = __riscv_vmor_mm_b64(m_odd, m_eq2, vl);

        vint64m1_t vmod3 = __riscv_vrem_vx_i64m1(vv, 3, vl);
        vbool64_t m_mod3_ne0 = __riscv_vmsne_vx_i64m1_b64(vmod3, 0, vl);
        vbool64_t m_eq3 = __riscv_vmseq_vx_i64m1_b64(vv, 3, vl);
        vbool64_t m_cond3 = __riscv_vmor_mm_b64(m_mod3_ne0, m_eq3, vl);

        vbool64_t m_prime = __riscv_vmand_mm_b64(m_gt1, m_cond2, vl);
        m_prime = __riscv_vmand_mm_b64(m_prime, m_cond3, vl);

        vint32mf2_t vout = __riscv_vmv_v_x_i32mf2(0, vl);
        vout = __riscv_vadd_vx_i32mf2_m(m_prime, vout, 1, vl);
        __riscv_vse32_v_i32mf2((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
