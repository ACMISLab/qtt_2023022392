/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5058
 * Dataset record id: teacher::codenet_c61d5600081db893_variant_a::grounded_direct_v1
 * sample_id: codenet_c61d5600081db893_variant_a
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
long long count_strided_quadruple_sum(const int *x, int n, int stride, int target) {
    long long hist[10] = {0};
    long long pair_sum[19] = {0};
    long long result = 0;

    if (x == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int v = x[i];
        if (v >= 0 && v <= 9) {
            hist[v] += 1;
        }
    }

    for (int a = 0; a < 10; ++a) {
        if (hist[a] == 0) {
            continue;
        }
        for (int b = 0; b < 10; ++b) {
            if (hist[b] == 0) {
                continue;
            }
            pair_sum[a + b] += hist[a] * hist[b];
        }
    }

    for (int s = 0; s <= 18; ++s) {
        int need = target - s;
        if (need >= 0 && need <= 18) {
            result += pair_sum[s] * pair_sum[need];
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_quadruple_sum(const int *x, int n, int stride, int target)
{
    long long hist[10] = {0};
    long long pair_sum[19] = {0};
    long long result = 0;

    if (x == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;
    long long h5 = 0, h6 = 0, h7 = 0, h8 = 0, h9 = 0;

    const int32_t *xs = (const int32_t *)x;
    size_t idx = 0;
    size_t step = (size_t)stride;
    size_t nsz = (size_t)n;
    ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    while (idx < nsz) {
        size_t remaining = nsz - idx;
        size_t count = (remaining + step - 1u) / step;
        size_t vl = __riscv_vsetvl_e32m1(count);

        vint32m1_t vx = __riscv_vlse32_v_i32m1(xs + idx, stride_bytes, vl);
        h0 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 0, vl), vl);
        h1 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 1, vl), vl);
        h2 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 2, vl), vl);
        h3 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 3, vl), vl);
        h4 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 4, vl), vl);
        h5 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 5, vl), vl);
        h6 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 6, vl), vl);
        h7 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 7, vl), vl);
        h8 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 8, vl), vl);
        h9 += (long long)__riscv_vcpop_m_b32(__riscv_vmseq_vx_i32m1_b32(vx, 9, vl), vl);

        idx += vl * step;
    }

    hist[0] = h0;
    hist[1] = h1;
    hist[2] = h2;
    hist[3] = h3;
    hist[4] = h4;
    hist[5] = h5;
    hist[6] = h6;
    hist[7] = h7;
    hist[8] = h8;
    hist[9] = h9;

    for (int a = 0; a < 10; ++a) {
        if (hist[a] == 0) {
            continue;
        }
        for (int b = 0; b < 10; ++b) {
            if (hist[b] == 0) {
                continue;
            }
            pair_sum[a + b] += hist[a] * hist[b];
        }
    }

    for (int s = 0; s <= 18; ++s) {
        int need = target - s;
        if (need >= 0 && need <= 18) {
            result += pair_sum[s] * pair_sum[need];
        }
    }

    return result;
}
