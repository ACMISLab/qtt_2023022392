/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4324
 * Dataset record id: teacher::codenet_a592e9572a6f84ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_a592e9572a6f84ca_simple_seed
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
int compute_sorted_weighted_sum(int *restrict aa, int L) {
    for (int i = 1; i < L; ++i) {
        int key = aa[i];
        int j = i - 1;
        while (j >= 0 && aa[j] > key) {
            aa[j + 1] = aa[j];
            --j;
        }
        aa[j + 1] = key;
    }

    int ret = 0;
    for (int i = 0; i < L; ++i) {
        ret = ret * 10 + aa[i];
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_sorted_weighted_sum(int *restrict aa, int L)
{
    if (L <= 0) {
        return 0;
    }

    for (int i = 1; i < L; ++i) {
        int key = aa[i];
        int pos = i;

        int k = 0;
        while (k < i) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - k));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(aa + k), vl);
            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(v, key, vl);
            long first = __riscv_vfirst_m_b32(m, vl);
            if (first >= 0) {
                pos = k + (int)first;
                break;
            }
            k += (int)vl;
        }

        if (pos != i) {
            int idx = i - pos;
            int32_t *base = (int32_t *)(aa + pos);

            while (idx > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)idx);
                idx -= (int)vl;
                vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(base + idx), vl);
                __riscv_vse32_v_i32m1((int32_t *)(base + idx + 1), vv, vl);
            }

            aa[pos] = key;
        }
    }

    int ret = 0;
    for (int i = 0; i < L; ++i) {
        ret = ret * 10 + aa[i];
    }
    return ret;
}
