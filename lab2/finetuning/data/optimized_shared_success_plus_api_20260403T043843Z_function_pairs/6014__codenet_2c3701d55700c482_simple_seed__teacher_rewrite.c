/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6014
 * Dataset record id: teacher::codenet_2c3701d55700c482_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2c3701d55700c482_simple_seed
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
int partition_mid_pivot(int *restrict x, int left, int right) {
    int i = left;
    int j = right;
    int pivot = x[(left + right) / 2];
    int done = 0;
    int cut = right;

    while (!done) {
        while (x[i] < pivot) {
            ++i;
        }
        while (pivot < x[j]) {
            --j;
        }

        if (i >= j) {
            cut = j;
            done = 1;
        } else {
            int tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;
            ++i;
            --j;
        }
    }

    return cut;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_mid_pivot(int *restrict x, int left, int right)
{
    int i = left;
    int j = right;
    int pivot = x[(left + right) / 2];

    for (;;) {
        while (i <= j) {
            size_t remaining = (size_t)(j - i + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vl);
            vbool32_t ge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);
            long pos = __riscv_vfirst_m_b32(ge, vl);
            if (pos >= 0) {
                i += (int)pos;
                break;
            }
            i += (int)vl;
        }

        while (i <= j) {
            size_t remaining = (size_t)(j - i + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            int start = j - (int)vl + 1;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(x + start), vl);

            vuint32m1_t idx = __riscv_vid_v_u32m1(vl);
            vuint32m1_t ridx = __riscv_vrsub_vx_u32m1(idx, (uint32_t)(vl - 1), vl);
            vint32m1_t vrev = __riscv_vrgather_vv_i32m1(v, ridx, vl);

            vbool32_t le = __riscv_vmsle_vx_i32m1_b32(vrev, pivot, vl);
            long pos_rev = __riscv_vfirst_m_b32(le, vl);
            if (pos_rev >= 0) {
                j = start + ((int)vl - 1 - (int)pos_rev);
                break;
            }
            j = start - 1;
        }

        if (i >= j) {
            return j;
        }

        int tmp = x[i];
        x[i] = x[j];
        x[j] = tmp;
        ++i;
        --j;
    }
}
