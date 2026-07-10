/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5506
 * Dataset record id: teacher::codenet_dac05c625bab9cf5_simple_seed::grounded_direct_v1
 * sample_id: codenet_dac05c625bab9cf5_simple_seed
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
int partition_pivot(int *restrict pnData, int n, int x)
{
    int iLess = 0;
    int iGreater = n - 1;
    while (iLess < iGreater) {
        while (iLess < iGreater && pnData[iLess] < x) {
            iLess++;
        }
        while (iLess < iGreater && pnData[iGreater] > x) {
            iGreater--;
        }
        if (iLess < iGreater) {
            int tmp = pnData[iLess];
            pnData[iLess] = pnData[iGreater];
            pnData[iGreater] = tmp;
            iLess++;
            iGreater--;
        }
    }
    return iLess;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_pivot(int *restrict pnData, int n, int x)
{
    int iLess = 0;
    int iGreater = n - 1;

    while (iLess < iGreater) {
        while (iLess < iGreater) {
            int remaining = iGreater - iLess;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(pnData + iLess), vl);
            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(v, x, vl);
            long pos = __riscv_vfirst_m_b32(m, vl);
            if (pos < 0) {
                iLess += (int)vl;
            } else {
                iLess += (int)pos;
                break;
            }
        }

        while (iLess < iGreater) {
            int remaining = iGreater - iLess;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(pnData + iGreater), neg_stride, vl);
            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, x, vl);
            long pos = __riscv_vfirst_m_b32(m, vl);
            if (pos < 0) {
                iGreater -= (int)vl;
            } else {
                iGreater -= (int)pos;
                break;
            }
        }

        if (iLess < iGreater) {
            int tmp = pnData[iLess];
            pnData[iLess] = pnData[iGreater];
            pnData[iGreater] = tmp;
            ++iLess;
            --iGreater;
        }
    }

    return iLess;
}
