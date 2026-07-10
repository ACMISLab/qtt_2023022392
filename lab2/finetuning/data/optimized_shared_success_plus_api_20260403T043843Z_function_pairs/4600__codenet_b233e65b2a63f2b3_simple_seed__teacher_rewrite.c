/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4600
 * Dataset record id: teacher::codenet_b233e65b2a63f2b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_b233e65b2a63f2b3_simple_seed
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
void sosuhantei(const int *x, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int v = x[i];
        int gt1 = v > 1;
        int is2 = v == 2;
        int odd = v & 1;
        int not_div3 = (v == 3) || (v % 3 != 0);
        out[i] = is2 || (gt1 && odd && not_div3);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sosuhantei(const int *x, int *out, int n)
{
    if (n <= 0) {
        return;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);

        vint32m1_t vand1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
        vbool32_t m_rem_ne0 = __riscv_vmsne_vx_i32m1_b32(vrem3, 0, vl);
        vbool32_t m_is3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);
        vbool32_t m_not_div3 = __riscv_vmor_mm_b32(m_is3, m_rem_ne0, vl);

        vbool32_t m_body = __riscv_vmand_mm_b32(m_gt1, m_odd, vl);
        m_body = __riscv_vmand_mm_b32(m_body, m_not_div3, vl);

        vbool32_t m_out = __riscv_vmor_mm_b32(m_is2, m_body, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vone, m_out, vl);
        __riscv_vse32_v_i32m1((int32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
