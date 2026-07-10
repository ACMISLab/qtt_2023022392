/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6259
 * Dataset record id: teacher::codenet_ce940ad8858e9cbf_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ce940ad8858e9cbf_simple_seed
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
int partition_exchange(int *restrict pnData, int left, int right, int x)
{
    int iLess = left;
    int iGreater = right;

    while (iLess < iGreater) {
        while (iLess < iGreater && pnData[iLess] < x) {
            ++iLess;
        }
        while (iLess < iGreater && pnData[iGreater] > x) {
            --iGreater;
        }
        if (iLess < iGreater) {
            int tmp = pnData[iLess];
            pnData[iLess] = pnData[iGreater];
            pnData[iGreater] = tmp;
            ++iLess;
            --iGreater;
        }
    }

    if (iLess == iGreater) {
        --iGreater;
    }

    return iGreater;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_exchange(int *restrict pnData, int left, int right, int x)
{
    int iLess = left;
    int iGreater = right;

    while (iLess < iGreater) {
        while (iLess < iGreater) {
            int remaining = iGreater - iLess;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(pnData + iLess), vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, (int32_t)x, vl);
            vbool32_t m_stop = __riscv_vmnot_m_b32(m_lt, vl);
            long pos = __riscv_vfirst_m_b32(m_stop, vl);
            if (pos >= 0) {
                iLess += (int)pos;
                break;
            }
            iLess += (int)vl;
        }

        while (iLess < iGreater) {
            int remaining = iGreater - iLess;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(pnData + iGreater),
                                                 -(ptrdiff_t)sizeof(int32_t), vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)x, vl);
            vbool32_t m_stop = __riscv_vmnot_m_b32(m_gt, vl);
            long pos = __riscv_vfirst_m_b32(m_stop, vl);
            if (pos >= 0) {
                iGreater -= (int)pos;
                break;
            }
            iGreater -= (int)vl;
        }
        if (iLess < iGreater) {
            int tmp = pnData[iLess];
            pnData[iLess] = pnData[iGreater];
            pnData[iGreater] = tmp;
            ++iLess;
            --iGreater;
        }
    }

    if (iLess == iGreater) {
        --iGreater;
    }

    return iGreater;
}
