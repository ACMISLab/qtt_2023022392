/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1292
 * Dataset record id: teacher::codenet_2e289c350024fb25_variant_a::grounded_direct_v1
 * sample_id: codenet_2e289c350024fb25_variant_a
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
int staged_stride_profile(const int *src, int src_len, int n, int stride, int rounds, int max_back, int *profile) {
    if (src == 0 || profile == 0 || src_len <= 0 || n <= 0 || n > 512 || stride <= 0 || rounds <= 0 || max_back <= 0) {
        return -1;
    }
    if ((n - 1) * stride >= src_len) {
        return -1;
    }

    int prev[512];
    int curr[512];

    for (int i = 0; i < n; ++i) {
        prev[i] = 0;
        curr[i] = 0;
    }
    prev[0] = src[0] > 0 ? src[0] : 0;

    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < n; ++i) {
            int pos = i * stride;
            int best = prev[i] + src[pos];

            for (int t = 1; t <= max_back && t <= i; ++t) {
                int from = i - t;
                int cand = prev[from] + src[pos];
                int penalty = src[from * stride];
                if (penalty < 0) {
                    penalty = -penalty;
                }
                cand -= penalty / (t + 1);
                if (cand > best) {
                    best = cand;
                }
            }

            if (i > 0 && best < curr[i - 1]) {
                best = (best + curr[i - 1]) / 2;
            }
            if (best < 0) {
                best = 0;
            }

            curr[i] = best;
        }

        for (int i = 0; i < n; ++i) {
            prev[i] = curr[i];
        }
    }

    int reduction = 0;
    for (int i = 0; i < n; ++i) {
        profile[i] = prev[i];
        if ((i & 1) == 0 || profile[i] > profile[i > 0 ? i - 1 : 0]) {
            reduction += profile[i];
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int staged_stride_profile(const int *src, int src_len, int n, int stride, int rounds, int max_back, int *profile)
{
    if (src == 0 || profile == 0 || src_len <= 0 || n <= 0 || n > 512 || stride <= 0 || rounds <= 0 || max_back <= 0) {
        return -1;
    }
    if ((n - 1) * stride >= src_len) {
        return -1;
    }

    int prev[512];
    int curr[512];
    int src_cache[512];

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev + i, vz, vl);
        __riscv_vse32_v_i32m1(curr + i, vz, vl);
        i += (int)vl;
    }

    prev[0] = src[0] > 0 ? src[0] : 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int r = 0; r < rounds; ++r) {
        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + i * stride, byte_stride, vl);
            __riscv_vse32_v_i32m1(src_cache + i, vsrc, vl);
            i += (int)vl;
        }

        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vp = __riscv_vle32_v_i32m1(prev + i, vl);
            vint32m1_t vs = __riscv_vle32_v_i32m1(src_cache + i, vl);
            vint32m1_t vb = __riscv_vadd_vv_i32m1(vp, vs, vl);
            __riscv_vse32_v_i32m1(curr + i, vb, vl);
            i += (int)vl;
        }

        int t_limit = max_back < (n - 1) ? max_back : (n - 1);
        for (int t = 1; t <= t_limit; ++t) {
            int denom = t + 1;
            int count = n - t;
            int j = 0;
            while (j < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
                vint32m1_t vprev_from = __riscv_vle32_v_i32m1(prev + j, vl);
                vint32m1_t vsrc_pos = __riscv_vle32_v_i32m1(src_cache + t + j, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vprev_from, vsrc_pos, vl);
                vint32m1_t vpen = __riscv_vle32_v_i32m1(src_cache + j, vl);
                vint32m1_t vsign = __riscv_vsra_vx_i32m1(vpen, 31, vl);
                vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vpen, vsign, vl), vsign, vl);
                vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(vabs, denom, vl);
                vint32m1_t vcand = __riscv_vsub_vv_i32m1(vsum, vdiv, vl);
                vint32m1_t vbest = __riscv_vle32_v_i32m1(curr + t + j, vl);
                __riscv_vse32_v_i32m1(curr + t + j, __riscv_vmax_vv_i32m1(vbest, vcand, vl), vl);
                j += (int)vl;
            }
        }

        if (curr[0] < 0) {
            curr[0] = 0;
        }
        for (int k = 1; k < n; ++k) {
            int best = curr[k];
            if (best < curr[k - 1]) {
                best = (best + curr[k - 1]) / 2;
            }
            if (best < 0) {
                best = 0;
            }
            curr[k] = best;
        }

        i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vc = __riscv_vle32_v_i32m1(curr + i, vl);
            __riscv_vse32_v_i32m1(prev + i, vc, vl);
            i += (int)vl;
        }
    }

    int reduction = 0;
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vp = __riscv_vle32_v_i32m1(prev + i, vl);
        __riscv_vse32_v_i32m1(profile + i, vp, vl);
        i += (int)vl;
    }

    for (int k = 0; k < n; ++k) {
        if ((k & 1) == 0 || profile[k] > profile[k > 0 ? k - 1 : 0]) {
            reduction += profile[k];
        }
    }

    return reduction;
}
