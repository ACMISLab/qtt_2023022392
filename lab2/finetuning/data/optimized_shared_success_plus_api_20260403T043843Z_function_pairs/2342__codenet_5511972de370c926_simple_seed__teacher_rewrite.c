/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2342
 * Dataset record id: teacher::codenet_5511972de370c926_simple_seed::grounded_direct_v1
 * sample_id: codenet_5511972de370c926_simple_seed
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
void isPrime_batch_simple(const int *nums, unsigned char *flags, int n){
    for (int i = 0; i < n; ++i){
        int x = *(nums + i);
        *(flags + i) = (unsigned char)((x > 1) && ((x == 2) || ((x % 2) != 0)));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void isPrime_batch_simple(const int *nums, unsigned char *flags, int n)
{
    if (n <= 0) return;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vx = __riscv_vle32_v_i32m8((const int32_t *)(nums + i), vl);

        vbool4_t m_gt1 = __riscv_vmsgt_vx_i32m8_b4(vx, 1, vl);
        vbool4_t m_eq2 = __riscv_vmseq_vx_i32m8_b4(vx, 2, vl);
        vint32m8_t vodd = __riscv_vand_vx_i32m8(vx, 1, vl);
        vbool4_t m_odd = __riscv_vmsne_vx_i32m8_b4(vodd, 0, vl);
        vbool4_t m_ok = __riscv_vmand_mm_b4(m_gt1, __riscv_vmor_mm_b4(m_eq2, m_odd, vl), vl);

        vuint8m2_t vout = __riscv_vmv_v_x_u8m2(0, vl);
        vout = __riscv_vmerge_vxm_u8m2(vout, 1, m_ok, vl);
        __riscv_vse8_v_u8m2((uint8_t *)(flags + i), vout, vl);

        i += (int)vl;
    }
}
