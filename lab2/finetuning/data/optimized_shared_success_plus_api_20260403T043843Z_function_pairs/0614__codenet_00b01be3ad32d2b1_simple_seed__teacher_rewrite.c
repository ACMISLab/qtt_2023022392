/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0614
 * Dataset record id: teacher::codenet_00b01be3ad32d2b1_simple_seed::grounded_direct_v1
 * sample_id: codenet_00b01be3ad32d2b1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void pull_nonzero_down_5cols(int H, int (*restrict a)[5]) {
    for (int i = H - 1; i >= 1; --i) {
        for (int j = 0; j < 5; ++j) {
            int moved = (a[i][j] != 0);
            for (int i2 = i - 1; i2 >= 0 && !moved; --i2) {
                if (a[i2][j] != 0) {
                    a[i][j] = a[i2][j];
                    a[i2][j] = 0;
                    moved = 1;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pull_nonzero_down_5cols(int H, int (*restrict a)[5])
{
    if (H <= 1) return;

    size_t vl = __riscv_vsetvl_e32m2(5);
    vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);

    for (int i = H - 1; i >= 1; --i) {
        int32_t *dst_row = (int32_t *)(void *)a[i];
        vint32m2_t vdst = __riscv_vle32_v_i32m2(dst_row, vl);

        vbool16_t m_need = __riscv_vmseq_vx_i32m2_b16(vdst, 0, vl);
        if (__riscv_vcpop_m_b16(m_need, vl) == 0) continue;

        for (int i2 = i - 1; i2 >= 0; --i2) {
            int32_t *src_row = (int32_t *)(void *)a[i2];
            vint32m2_t vsrc = __riscv_vle32_v_i32m2((const int32_t *)src_row, vl);

            vint32m2_t vnew = __riscv_vmerge_vvm_i32m2(vdst, vsrc, m_need, vl);
            vbool16_t m_moved = __riscv_vmsne_vv_i32m2_b16(vnew, vdst, vl);

            if (__riscv_vcpop_m_b16(m_moved, vl)) {
                vint32m2_t vsrc_new = __riscv_vmerge_vvm_i32m2(vsrc, vzero, m_moved, vl);
                __riscv_vse32_v_i32m2(src_row, vsrc_new, vl);
            }

            vdst = vnew;
            m_need = __riscv_vmseq_vx_i32m2_b16(vdst, 0, vl);
            if (__riscv_vcpop_m_b16(m_need, vl) == 0) break;
        }

        __riscv_vse32_v_i32m2(dst_row, vdst, vl);
    }
}
