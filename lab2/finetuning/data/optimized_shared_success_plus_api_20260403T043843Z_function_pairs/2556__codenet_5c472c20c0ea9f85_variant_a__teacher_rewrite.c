/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2556
 * Dataset record id: teacher::codenet_5c472c20c0ea9f85_variant_a::grounded_direct_v1
 * sample_id: codenet_5c472c20c0ea9f85_variant_a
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
int best_nondecreasing_strided_window(const int *a, int n, int stride, int window, int *best_pos) {
    if (best_pos) {
        *best_pos = -1;
    }
    if (!a || n <= 0 || stride <= 0 || window <= 1 || window > n) {
        return 0;
    }

    int found = 0;
    int best_sum = 0;

    for (int i = 0; i + window <= n; ++i) {
        int ordered = 1;
        int sum = a[i * stride];

        for (int j = 1; j < window; ++j) {
            int cur = a[(i + j) * stride];
            int prev = a[(i + j - 1) * stride];
            if (cur < prev) {
                ordered = 0;
                break;
            }
            sum += cur;
        }

        if (ordered && (!found || sum > best_sum)) {
            found = 1;
            best_sum = sum;
            if (best_pos) {
                *best_pos = i;
            }
        }
    }

    return found ? best_sum : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_nondecreasing_strided_window(const int *a, int n, int stride, int window, int *best_pos)
{
    if (best_pos) {
        *best_pos = -1;
    }
    if (!a || n <= 0 || stride <= 0 || window <= 1 || window > n) {
        return 0;
    }

    int found = 0;
    int best_sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i + window <= n; ++i) {
        const int first = a[i * stride];
        int ordered = 1;

        vint32m1_t vacc = vzero;

        int j = 1;
        while (j < window) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));
            const int *cur_base = a + (i + j) * stride;
            const int *prev_base = a + (i + j - 1) * stride;

            const vint32m1_t vcur = __riscv_vlse32_v_i32m1((const int32_t *)cur_base, byte_stride, vl);
            const vint32m1_t vprev = __riscv_vlse32_v_i32m1((const int32_t *)prev_base, byte_stride, vl);

            const vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            if (__riscv_vfirst_m_b32(m_lt, vl) >= 0) {
                ordered = 0;
                break;
            }

            vacc = __riscv_vadd_vv_i32m1(vacc, vcur, vl);
            j += (int)vl;
        }

        int sum = 0;
        if (ordered) {
            const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            sum = first + __riscv_vmv_x_s_i32m1_i32(red);
        }

        if (ordered && (!found || sum > best_sum)) {
            found = 1;
            best_sum = sum;
            if (best_pos) {
                *best_pos = i;
            }
        }
    }

    return found ? best_sum : 0;
}
