/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3568
 * Dataset record id: teacher::codenet_88c59e4c96f71123_simple_seed::grounded_direct_v1
 * sample_id: codenet_88c59e4c96f71123_simple_seed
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
int partition_with_mid_pivot(int *restrict x, int left, int right, int *restrict has_left_part)
{
    int i = left;
    int j = right;
    int pivot = x[(left + right) / 2];

    while (i < j) {
        while (x[i] < pivot) {
            i++;
        }
        while (pivot < x[j]) {
            j--;
        }
        if (i < j) {
            int t = x[i];
            x[i] = x[j];
            x[j] = t;
            i++;
            j--;
        }
    }

    *has_left_part = (left < i - 1);
    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_with_mid_pivot(int *restrict x, int left, int right, int *restrict has_left_part)
{
    int i = left;
    int j = right;
    int pivot = x[(left + right) / 2];

    while (i < j) {
        for (;;) {
            if (i >= j) break;
            size_t avl = (size_t)(j - i + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
            vint32m1_t vp = __riscv_vmv_v_x_i32m1(pivot, vl);
            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vx, vp, vl);
            long pos = __riscv_vfirst_m_b32(__riscv_vmnot_m_b32(mlt, vl), vl);
            if (pos < 0) {
                i += (int)vl;
            } else {
                i += (int)pos;
                break;
            }
        }

        for (;;) {
            if (i >= j) break;
            size_t avl = (size_t)(j - i + 1);
            size_t vl = __riscv_vsetvl_e32m1(avl);
            vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(x + j), -(long)sizeof(int32_t), vl);
            vint32m1_t vp = __riscv_vmv_v_x_i32m1(pivot, vl);
            vbool32_t mgt = __riscv_vmslt_vv_i32m1_b32(vp, vx, vl);
            long pos = __riscv_vfirst_m_b32(__riscv_vmnot_m_b32(mgt, vl), vl);
            if (pos < 0) {
                j -= (int)vl;
            } else {
                j -= (int)pos;
                break;
            }
        }

        if (i < j) {
            int t = x[i];
            x[i] = x[j];
            x[j] = t;
            i++;
            j--;
        }
    }

    *has_left_part = (left < i - 1);
    return i;
}
