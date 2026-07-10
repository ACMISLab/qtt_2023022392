/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3798
 * Dataset record id: teacher::codenet_91c4f36eab51643b_variant_a::grounded_direct_v1
 * sample_id: codenet_91c4f36eab51643b_variant_a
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
int count_strided_k_sum(const int *data, int n, int k, int target, int stride) {
    if (data == 0 || n <= 0 || k <= 0 || k > n || stride <= 0) {
        return 0;
    }
    if (k > 64) {
        return 0;
    }

    int idx[64];
    for (int i = 0; i < k; ++i) {
        idx[i] = i;
    }

    int matches = 0;
    while (1) {
        int sum = 0;
        for (int d = 0; d < k; ++d) {
            sum += data[idx[d] * stride];
        }
        if (sum == target) {
            matches++;
        }

        int p = k - 1;
        while (p >= 0 && idx[p] == n - k + p) {
            p--;
        }
        if (p < 0) {
            break;
        }

        idx[p]++;
        for (int j = p + 1; j < k; ++j) {
            idx[j] = idx[j - 1] + 1;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *data, int n, int k, int target, int stride)
{
    if (data == 0 || n <= 0 || k <= 0 || k > n || stride <= 0) {
        return 0;
    }
    if (k > 64) {
        return 0;
    }

    int idx[64];
    for (int i = 0; i < k; ++i) {
        idx[i] = i;
    }

    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)k);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int d = 0;
        while (d < k) {
            int run = 1;
            while (d + run < k && idx[d + run] == idx[d] + run) {
                ++run;
            }

            int t = 0;
            while (t < run) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run - t));
                const int *base = data + (idx[d + t] * stride);
                vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                t += (int)vl;
            }

            d += run;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int sum = __riscv_vmv_x_s_i32m1_i32(vred);

        if (sum == target) {
            matches++;
        }

        int p = k - 1;
        while (p >= 0 && idx[p] == n - k + p) {
            p--;
        }
        if (p < 0) {
            break;
        }

        idx[p]++;
        for (int j = p + 1; j < k; ++j) {
            idx[j] = idx[j - 1] + 1;
        }
    }

    return matches;
}
