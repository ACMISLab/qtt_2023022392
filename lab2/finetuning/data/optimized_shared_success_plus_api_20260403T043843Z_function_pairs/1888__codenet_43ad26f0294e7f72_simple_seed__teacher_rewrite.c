/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1888
 * Dataset record id: teacher::codenet_43ad26f0294e7f72_simple_seed::grounded_direct_v1
 * sample_id: codenet_43ad26f0294e7f72_simple_seed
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
void number(const char *begin, int *out, int n) {
    int i = 0;
    while (i < n) {
        int ch = *(begin + i);
        int is_digit = (ch >= '0' && ch <= '9');
        *(out + i) = is_digit * (ch - '0') + (1 - is_digit) * (-1);
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void number(const char *begin, int *out, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(begin + i), vl);
        vbool8_t m_ge0 = __riscv_vmsgeu_vx_u8m1_b8(v, (uint8_t)'0', vl);
        vbool8_t m_le9 = __riscv_vmsleu_vx_u8m1_b8(v, (uint8_t)'9', vl);
        vbool8_t m_digit = __riscv_vmand_mm_b8(m_ge0, m_le9, vl);

        vuint8m1_t vdig8 = __riscv_vsub_vx_u8m1(v, (uint8_t)'0', vl);
        vuint16m2_t vdig16 = __riscv_vzext_vf2_u16m2(vdig8, vl);
        vuint32m4_t vdig32 = __riscv_vzext_vf2_u32m4(vdig16, vl);

        vuint32m4_t vminus1 = __riscv_vmv_v_x_u32m4(0xFFFFFFFFu, vl);
        vuint32m4_t vout = __riscv_vmerge_vvm_u32m4(vminus1, vdig32, m_digit, vl);
        __riscv_vse32_v_u32m4((uint32_t *)(out + i), vout, vl);

        i += (int)vl;
    }
}
