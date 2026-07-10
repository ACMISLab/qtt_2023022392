/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3396
 * Dataset record id: teacher::codenet_811a85314556b999_variant_a::grounded_direct_v1
 * sample_id: codenet_811a85314556b999_variant_a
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
long long count_strided_quadruples_sum(const int *values, int length, int stride, int target, long long min_pair_contrib)
{
    int freq[10] = {0};
    long long pair_count[19] = {0};
    long long total = 0;
    int i, a, b, s;

    if (values == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < length; i += stride) {
        int v = *(values + i);
        if (v >= 0 && v <= 9) {
            freq[v] += 1;
        }
    }

    for (a = 0; a <= 9; ++a) {
        if (freq[a] == 0) {
            continue;
        }
        for (b = 0; b <= 9; ++b) {
            if (freq[b] == 0) {
                continue;
            }
            pair_count[a + b] += (long long)freq[a] * (long long)freq[b];
        }
    }

    for (s = 0; s <= 18; ++s) {
        int t = target - s;
        if (t >= 0 && t <= 18) {
            long long contrib = pair_count[s] * pair_count[t];
            if (contrib >= min_pair_contrib) {
                total += contrib;
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_quadruples_sum(const int *values, int length, int stride, int target, long long min_pair_contrib)
{
    int freq[10] = {0};
    long long pair_count[19] = {0};
    long long total = 0;

    if (values == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int n = (length - 1) / stride + 1;
    int j = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (j < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
        vint32m1_t vv = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)j * (ptrdiff_t)stride, byte_stride, vl);

        for (int d = 0; d <= 9; ++d) {
            vbool32_t md = __riscv_vmseq_vx_i32m1_b32(vv, d, vl);
            freq[d] += (int)__riscv_vcpop_m_b32(md, vl);
        }

        j += (int)vl;
    }

    for (int a = 0; a <= 9; ++a) {
        if (freq[a] == 0) {
            continue;
        }
        for (int b = 0; b <= 9; ++b) {
            if (freq[b] == 0) {
                continue;
            }
            pair_count[a + b] += (long long)freq[a] * (long long)freq[b];
        }
    }

    for (int s = 0; s <= 18; ++s) {
        int t = target - s;
        if (t >= 0 && t <= 18) {
            long long contrib = pair_count[s] * pair_count[t];
            if (contrib >= min_pair_contrib) {
                total += contrib;
            }
        }
    }

    return total;
}
