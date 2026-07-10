/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3704
 * Dataset record id: teacher::codenet_8e1a2c4d2272ee7f_simple_seed::grounded_direct_v1
 * sample_id: codenet_8e1a2c4d2272ee7f_simple_seed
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
int mark_row_chains(const int *stone, int w, unsigned char *to_disappear) {
    int exist_chain = 0;
    for (int i = 0; i < w; ++i) {
        to_disappear[i] = 0;
        if (i >= 2) {
            int v = stone[i];
            if (v != -1 && v == stone[i - 1] && v == stone[i - 2]) {
                exist_chain = 1;
                to_disappear[i] = 1;
                to_disappear[i - 1] = 1;
                to_disappear[i - 2] = 1;
            }
        }
    }
    return exist_chain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_row_chains(const int *stone, int w, unsigned char *to_disappear)
{
    int exist_chain = 0;
    if (w <= 0) {
        return 0;
    }

    for (int i = 0; i < w; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(w - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(to_disappear + i), vz, vl);
        i += (int)vl;
    }

    if (w < 3) {
        return 0;
    }

    for (int i = 2; i < w; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(w - i));

        vint32m4_t vcur = __riscv_vle32_v_i32m4((const int32_t *)(stone + i), vl);
        vint32m4_t vp1 = __riscv_vle32_v_i32m4((const int32_t *)(stone + i - 1), vl);
        vint32m4_t vp2 = __riscv_vle32_v_i32m4((const int32_t *)(stone + i - 2), vl);

        vbool8_t m_ne = __riscv_vmsne_vx_i32m4_b8(vcur, -1, vl);
        vbool8_t m_eq1 = __riscv_vmseq_vv_i32m4_b8(vcur, vp1, vl);
        vbool8_t m_eq2 = __riscv_vmseq_vv_i32m4_b8(vcur, vp2, vl);
        vbool8_t m = __riscv_vmand_mm_b8(m_eq1, m_eq2, vl);
        m = __riscv_vmand_mm_b8(m, m_ne, vl);

        if (__riscv_vcpop_m_b8(m, vl) != 0) {
            exist_chain = 1;
            size_t vl8 = __riscv_vsetvl_e8m1(vl);
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl8);
            __riscv_vse8_v_u8m1_m(m, (uint8_t *)(to_disappear + i), vone, vl8);
            __riscv_vse8_v_u8m1_m(m, (uint8_t *)(to_disappear + i - 1), vone, vl8);
            __riscv_vse8_v_u8m1_m(m, (uint8_t *)(to_disappear + i - 2), vone, vl8);
        }

        i += (int)vl;
    }

    return exist_chain;
}
