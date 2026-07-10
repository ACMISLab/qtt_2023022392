/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0657
 * Dataset record id: teacher::codenet_054dba0b6725cdd0_simple_seed::grounded_direct_v1
 * sample_id: codenet_054dba0b6725cdd0_simple_seed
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
void search_min_dh_pair(const int this_dh[2], int min_dh[2], int res[2]) {
    for (int y = 1; y <= 150; ++y) {
        for (int x = y + 1; x <= 150; ++x) {
            int dh0 = x * x + y * y;
            int dh1 = y;
            int gt_this = (this_dh[0] < dh0) || (this_dh[0] == dh0 && this_dh[1] < dh1);
            int lt_min = (dh0 < min_dh[0]) || (dh0 == min_dh[0] && dh1 < min_dh[1]);
            if (gt_this && lt_min) {
                min_dh[0] = dh0;
                min_dh[1] = dh1;
                res[0] = y;
                res[1] = x;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void search_min_dh_pair(const int this_dh[2], int min_dh[2], int res[2])
{
    int32_t x2[150];
    for (int i = 0; i < 150; ++i) {
        int x = i + 1;
        x2[i] = (int32_t)(x * x);
    }

    int this0 = this_dh[0];
    int this1 = this_dh[1];
    int min0 = min_dh[0];
    int min1 = min_dh[1];

    for (int y = 1; y <= 150; ++y) {
        const int32_t y2 = (int32_t)(y * y);

        int idx = y; /* x starts at y+1, index is (x-1) */
        while (idx < 150) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(150 - idx));
            vint32m1_t vx2 = __riscv_vle32_v_i32m1((const int32_t *)(x2 + idx), vl);
            vint32m1_t vdh0 = __riscv_vadd_vx_i32m1(vx2, y2, vl);

            vbool32_t m_this;
            if (y > this1) {
                m_this = __riscv_vmsge_vx_i32m1_b32(vdh0, this0, vl);
            } else {
                m_this = __riscv_vmsgt_vx_i32m1_b32(vdh0, this0, vl);
            }

            vbool32_t m_min;
            if (y < min1) {
                m_min = __riscv_vmsle_vx_i32m1_b32(vdh0, min0, vl);
            } else {
                m_min = __riscv_vmslt_vx_i32m1_b32(vdh0, min0, vl);
            }

            vbool32_t m = __riscv_vmand_mm_b32(m_this, m_min, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                int x = idx + (int)first + 1;
                int dh0 = x * x + (int)y2;
                min0 = dh0;
                min1 = y;
                min_dh[0] = dh0;
                min_dh[1] = y;
                res[0] = y;
                res[1] = x;
                break;
            }

            idx += (int)vl;
        }
    }
}
