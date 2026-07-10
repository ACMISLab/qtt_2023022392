/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3325
 * Dataset record id: teacher::codenet_7e66fbaba4e0c456_variant_a::grounded_direct_v1
 * sample_id: codenet_7e66fbaba4e0c456_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int stride_mask_partition_score(const int *a, int n, int stride, unsigned int mask, int *left, int *right)
{
    if (!a || !left || !right || n <= 0 || stride <= 0) {
        return 0;
    }

    stride %= n;
    if (stride == 0) {
        stride = 1;
    }

    int ln = 0;
    int rn = 0;
    int idx = 0;
    int left_abs = 0;
    int right_weight = 0;

    for (int t = 0; t < n; ++t) {
        int v = *(a + idx);
        if ((mask >> (t & 31)) & 1u) {
            right[rn++] = v;
            right_weight += v + (t & 3);
        } else {
            left[ln++] = v;
            left_abs += (v >= 0) ? v : -v;
        }

        idx += stride;
        if (idx >= n) {
            idx -= n;
        }
    }

    int left_reduce = 0;
    for (int k = 0; k < ln; ++k) {
        if ((k & 1) == 0) {
            left_reduce += left[k];
        } else {
            left_reduce -= left[k];
        }
        if (left_reduce < 0) {
            left_reduce = -left_reduce;
        }
    }

    int right_reduce = 0;
    for (int k = 0; k < rn; ++k) {
        int x = right[k];
        if (x > 0) {
            right_reduce += x;
        } else {
            right_reduce -= x;
        }

        if (right_reduce > left_reduce + left_abs) {
            right[k] = x - (k % 3);
        } else if ((k % 4) == 0) {
            right[k] = x + 1;
        }
    }

    for (int k = 0; k < ln; ++k) {
        if (left[k] < right_reduce) {
            left[k] += (right_weight > left_reduce) ? 2 : -1;
        }
    }

    return (right_reduce + right_weight) - (left_reduce + left_abs) + (rn - ln);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_mask_partition_score(const int *a, int n, int stride, unsigned int mask, int *left, int *right)
{
    if (!a || !left || !right || n <= 0 || stride <= 0) {
        return 0;
    }

    stride %= n;
    if (stride == 0) {
        stride = 1;
    }

    int ln = 0;
    int rn = 0;
    int idx = 0;
    int left_abs = 0;
    int right_weight = 0;

    for (int t = 0; t < n; ++t) {
        int v = a[idx];
        if ((mask >> (t & 31)) & 1u) {
            right[rn++] = v;
            right_weight += v + (t & 3);
        } else {
            left[ln++] = v;
            left_abs += (v >= 0) ? v : -v;
        }

        idx += stride;
        if (idx >= n) {
            idx -= n;
        }
    }

    int left_reduce = 0;
    for (int k = 0; k < ln; ++k) {
        if ((k & 1) == 0) {
            left_reduce += left[k];
        } else {
            left_reduce -= left[k];
        }
        if (left_reduce < 0) {
            left_reduce = -left_reduce;
        }
    }

    int right_reduce = 0;
    for (int k = 0; k < rn; ++k) {
        int x = right[k];
        if (x > 0) {
            right_reduce += x;
        } else {
            right_reduce -= x;
        }

        if (right_reduce > left_reduce + left_abs) {
            right[k] = x - (k % 3);
        } else if ((k % 4) == 0) {
            right[k] = x + 1;
        }
    }

    int delta = (right_weight > left_reduce) ? 2 : -1;
    int k = 0;
    while (k < ln) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(ln - k));
        vint32m1_t vleft = __riscv_vle32_v_i32m1(left + k, vl);
        vbool32_t m = __riscv_vmslt_vx_i32m1_b32(vleft, right_reduce, vl);
        vleft = __riscv_vadd_vx_i32m1_m(m, vleft, delta, vl);
        __riscv_vse32_v_i32m1(left + k, vleft, vl);
        k += (int)vl;
    }

    return (right_reduce + right_weight) - (left_reduce + left_abs) + (rn - ln);
}
