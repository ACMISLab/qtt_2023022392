/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5483
 * Dataset record id: teacher::codenet_da07c3e81e1d6bdc_variant_a::grounded_direct_v1
 * sample_id: codenet_da07c3e81e1d6bdc_variant_a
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
int count_target_combinations_strided(const int *data, int n, int k, int stride, int target) {
    if (data == 0 || n <= 0 || k <= 0 || stride <= 0) {
        return 0;
    }

    int m = 0;
    for (int i = 0; i < n; i += stride) {
        m++;
    }
    if (k > m) {
        return 0;
    }

    int idx[k];
    for (int i = 0; i < k; ++i) {
        idx[i] = i;
    }

    int matches = 0;
    while (1) {
        long long sum = 0;
        for (int i = 0; i < k; ++i) {
            int offset = idx[i] * stride;
            sum += data[offset];
        }
        if (sum == target) {
            matches++;
        }

        int p = k - 1;
        while (p >= 0 && idx[p] == (m - k + p)) {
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
int count_target_combinations_strided(const int *data, int n, int k, int stride, int target)
{
    if (data == 0 || n <= 0 || k <= 0 || stride <= 0) {
        return 0;
    }

    int m = 0;
    for (int i = 0; i < n; i += stride) {
        m++;
    }
    if (k > m) {
        return 0;
    }

    int sampled[m];
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(data + i * stride, byte_stride, vl);
        __riscv_vse32_v_i32m1(sampled + i, vs, vl);
        i += (int)vl;
    }

    int idx[k];
    for (int i = 0; i < k; ++i) {
        idx[i] = i;
    }

    int gathered[k];
    int matches = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (1) {
        for (int i = 0; i < k; ++i) {
            gathered[i] = sampled[idx[i]];
        }

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        int i = 0;
        for (; i + (int)vlmax <= k; i += (int)vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1(gathered + i, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
        }
        if (i < k) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(gathered + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        long long sum = (long long)__riscv_vmv_x_s_i32m1_i32(red);

        if (sum == (long long)target) {
            matches++;
        }

        int p = k - 1;
        while (p >= 0 && idx[p] == (m - k + p)) {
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
