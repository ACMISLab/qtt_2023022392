/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3846
 * Dataset record id: teacher::codenet_936c07fc976b6af7_simple_seed::grounded_direct_v1
 * sample_id: codenet_936c07fc976b6af7_simple_seed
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
void partition_by_pivot(int *restrict pnData, int left, int right, int x) {
    int iLess = left;
    int iGreater = right;

    while (iLess <= iGreater) {
        while (iLess <= right && pnData[iLess] < x) {
            ++iLess;
        }
        while (iGreater >= left && pnData[iGreater] > x) {
            --iGreater;
        }
        if (iLess <= iGreater) {
            int tmp = pnData[iLess];
            pnData[iLess] = pnData[iGreater];
            pnData[iGreater] = tmp;
            ++iLess;
            --iGreater;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void partition_by_pivot(int *restrict pnData, int left, int right, int x)
{
    int iLess = left;
    int iGreater = right;
    const int32_t pivot = (int32_t)x;

    while (iLess <= iGreater) {
        while (iLess <= right) {
            size_t avl = (size_t)(right - iLess + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t v =
                __riscv_vle32_v_i32m1((const int32_t *)(pnData + iLess), vl);

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
            vbool32_t m_fail = __riscv_vmnot_m_b32(m_lt, vl);
            long pos = __riscv_vfirst_m_b32(m_fail, vl);
            if (pos >= 0) {
                iLess += (int)pos;
                break;
            }
            iLess += (int)vl;
        }

        while (iGreater >= left) {
            size_t avl = (size_t)(iGreater - left + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            int start = iGreater - (int)vl + 1;
            vint32m1_t v =
                __riscv_vle32_v_i32m1((const int32_t *)(pnData + start), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vmax =
                __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
            vuint32m1_t ridx = __riscv_vsub_vv_u32m1(vmax, vid, vl);
            vint32m1_t vrev = __riscv_vrgather_vv_i32m1(v, ridx, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vrev, pivot, vl);
            vbool32_t m_fail = __riscv_vmnot_m_b32(m_gt, vl);
            long pos = __riscv_vfirst_m_b32(m_fail, vl);
            if (pos >= 0) {
                iGreater -= (int)pos;
                break;
            }
            iGreater -= (int)vl;
        }

        if (iLess <= iGreater) {
            int tmp = pnData[iLess];
            pnData[iLess] = pnData[iGreater];
            pnData[iGreater] = tmp;
            ++iLess;
            --iGreater;
        }
    }
}
