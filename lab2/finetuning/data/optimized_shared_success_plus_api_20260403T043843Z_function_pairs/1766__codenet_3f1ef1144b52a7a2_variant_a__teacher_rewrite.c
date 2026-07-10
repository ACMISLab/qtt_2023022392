/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1766
 * Dataset record id: teacher::codenet_3f1ef1144b52a7a2_variant_a::grounded_direct_v1
 * sample_id: codenet_3f1ef1144b52a7a2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int find_chain_centroids(const int *weights, int n, int stride, int *centroid_idx, int centroid_cap) {
    if (weights == 0 || centroid_idx == 0 || n <= 0 || stride <= 0 || centroid_cap <= 0) {
        return 0;
    }

    long long total = 0;
    int i = 0;
    while (i < n) {
        long long w = (long long)weights[i * stride];
        if (w < 0) {
            w = -w;
        }
        total += w;
        i++;
    }

    long long left_sum = 0;
    int found = 0;
    i = 0;
    while (i < n) {
        long long w = (long long)weights[i * stride];
        if (w < 0) {
            w = -w;
        }

        long long right_sum = total - left_sum - w;
        int is_centroid = 1;

        if (left_sum > total / 2) {
            is_centroid = 0;
        }
        if (right_sum > total / 2) {
            is_centroid = 0;
        }

        if (is_centroid && found < centroid_cap) {
            centroid_idx[found] = i;
            found++;
        }

        left_sum += w;
        i++;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_chain_centroids(const int *weights, int n, int stride, int *centroid_idx, int centroid_cap)
{
    if (weights == 0 || centroid_idx == 0 || n <= 0 || stride <= 0 || centroid_cap <= 0) {
        return 0;
    }

    long long total = 0;
    int i = 0;
    if (stride == 1) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        const int step = (int)vl;
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

        for (; i + step <= n; i += step) {
            vint32m1_t vw = __riscv_vle32_v_i32m1(weights + i, vl);
            vint64m2_t w64 = __riscv_vsext_vf2_i64m2(vw, vl);
            vint64m2_t sign = __riscv_vsra_vx_i64m2(w64, 63, vl);
            vint64m2_t a = __riscv_vxor_vv_i64m2(w64, sign, vl);
            a = __riscv_vsub_vv_i64m2(a, sign, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, a, vl);
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
        total = __riscv_vmv_x_s_i64m1_i64(red);
    } else {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        const int step = (int)vl;
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);

        for (; i + step <= n; i += step) {
            vint32m1_t vw =
                __riscv_vlse32_v_i32m1(weights + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vint64m2_t w64 = __riscv_vsext_vf2_i64m2(vw, vl);
            vint64m2_t sign = __riscv_vsra_vx_i64m2(w64, 63, vl);
            vint64m2_t a = __riscv_vxor_vv_i64m2(w64, sign, vl);
            a = __riscv_vsub_vv_i64m2(a, sign, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, a, vl);
        }

        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
        total = __riscv_vmv_x_s_i64m1_i64(red);
    }

    for (; i < n; ++i) {
        long long w = (long long)weights[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (w < 0) {
            w = -w;
        }
        total += w;
    }

    long long left_sum = 0;
    int found = 0;
    long long half = total / 2;
    i = 0;
    while (i < n) {
        long long w = (long long)weights[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (w < 0) {
            w = -w;
        }

        long long right_sum = total - left_sum - w;
        int is_centroid = 1;

        if (left_sum > half) {
            is_centroid = 0;
        }
        if (right_sum > half) {
            is_centroid = 0;
        }

        if (is_centroid && found < centroid_cap) {
            centroid_idx[found] = i;
            found++;
        }

        left_sum += w;
        i++;
    }

    return found;
}
