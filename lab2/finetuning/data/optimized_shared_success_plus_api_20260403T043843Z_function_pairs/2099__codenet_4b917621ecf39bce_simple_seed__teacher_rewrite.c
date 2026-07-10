/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2099
 * Dataset record id: teacher::codenet_4b917621ecf39bce_simple_seed::grounded_direct_v1
 * sample_id: codenet_4b917621ecf39bce_simple_seed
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
void simple_seed(const int *restrict L, int *restrict M, int *restrict M_max) {
    int j = 0;
    for (int i = 0; i < 200 && L[i] <= 1000000; ++i) {
        if (L[i] % 2 == 1) {
            M[j++] = L[i];
        }
    }
    *M_max = j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const int *restrict L, int *restrict M, int *restrict M_max)
{
    int j = 0;
    for (int i = 0; i < 200; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(200 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(L + i), vl);

        vbool32_t m_stop = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)1000000, vl);
        vbool32_t m_prefix = __riscv_vmsbf_m_b32(m_stop, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)0, vl);
        vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, (int32_t)1, vl);
        vbool32_t m_lsb = __riscv_vmseq_vx_i32m1_b32(vlsb, (int32_t)1, vl);

        vbool32_t m_odd = __riscv_vmand_mm_b32(m_pos, m_lsb, vl);
        m_odd = __riscv_vmand_mm_b32(m_odd, m_prefix, vl);

        size_t cnt = __riscv_vcpop_m_b32(m_odd, vl);
        if (cnt != 0) {
            vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_odd, vl);
            size_t vl_out = __riscv_vsetvl_e32m1(cnt);
            __riscv_vse32_v_i32m1((int32_t *)(M + j), packed, vl_out);
            j += (int)cnt;
        }

        if (__riscv_vfirst_m_b32(m_stop, vl) >= 0) {
            break;
        }

        i += (int)vl;
    }

    *M_max = j;
}
