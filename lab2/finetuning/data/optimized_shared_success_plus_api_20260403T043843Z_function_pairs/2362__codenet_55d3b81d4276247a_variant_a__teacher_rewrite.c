/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2362
 * Dataset record id: teacher::codenet_55d3b81d4276247a_variant_a::grounded_direct_v1
 * sample_id: codenet_55d3b81d4276247a_variant_a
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
long long count_stride_filtered_unique_permutations(const int *a, int n, int stride, long long bias) {
    if (a == 0 || n <= 0 || n > 10 || stride <= 0) {
        return 0;
    }

    int idx[10];
    int sorted[10];
    for (int i = 0; i < n; ++i) {
        idx[i] = i;
        sorted[i] = *(a + i);
    }

    for (int i = 1; i < n; ++i) {
        int key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            --j;
        }
        sorted[j + 1] = key;
    }

    long long dup_factor = 1;
    int run = 1;
    for (int i = 1; i <= n; ++i) {
        if (i < n && sorted[i] == sorted[i - 1]) {
            ++run;
        } else {
            for (int k = 2; k <= run; ++k) {
                dup_factor *= k;
            }
            run = 1;
        }
    }

    long long count = 0;
    while (1) {
        long long reduced = 0;
        int lane = 0;
        for (int i = 0; i < n; i += stride) {
            int v = *(a + idx[i]);
            if ((lane & 1) == 0) {
                reduced += v;
            } else {
                reduced -= v;
            }
            if (v < 0) {
                reduced -= 1;
            }
            ++lane;
        }
        if (reduced > bias) {
            ++count;
        }

        int p = n - 2;
        while (p >= 0 && idx[p] >= idx[p + 1]) {
            --p;
        }
        if (p < 0) {
            break;
        }

        int q = n - 1;
        while (idx[q] <= idx[p]) {
            --q;
        }

        int tmp = idx[p];
        idx[p] = idx[q];
        idx[q] = tmp;

        int l = p + 1;
        int r = n - 1;
        while (l < r) {
            tmp = idx[l];
            idx[l] = idx[r];
            idx[r] = tmp;
            ++l;
            --r;
        }
    }

    return count / dup_factor;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_stride_filtered_unique_permutations(const int *a, int n, int stride, long long bias)
{
    if (a == 0 || n <= 0 || n > 10 || stride <= 0) {
        return 0;
    }

    int idx[10];
    int sorted[10];
    for (int i = 0; i < n; ++i) {
        idx[i] = i;
        sorted[i] = *(a + i);
    }

    for (int i = 1; i < n; ++i) {
        int key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            --j;
        }
        sorted[j + 1] = key;
    }

    long long dup_factor = 1;
    int run = 1;
    for (int i = 1; i <= n; ++i) {
        if (i < n && sorted[i] == sorted[i - 1]) {
            ++run;
        } else {
            for (int k = 2; k <= run; ++k) {
                dup_factor *= k;
            }
            run = 1;
        }
    }

    long long count = 0;
    while (1) {
        int lane_count = (n + stride - 1) / stride;
        if (lane_count > 0) {
            size_t vl32 = __riscv_vsetvl_e32m4((size_t)lane_count);
            long idx_bstride = (long)stride * (long)sizeof(int);

            vint32m4_t vidx = __riscv_vlse32_v_i32m4((const int32_t *)idx, idx_bstride, vl32);
            vuint32m4_t voff = __riscv_vreinterpret_v_i32m4_u32m4(vidx);
            voff = __riscv_vsll_vx_u32m4(voff, 2, vl32);
            vint32m4_t vvals = __riscv_vloxei32_v_i32m4((const int32_t *)a, voff, vl32);

            vuint32m4_t vpos = __riscv_vid_v_u32m4(vl32);
            vuint32m4_t vpar = __riscv_vand_vx_u32m4(vpos, 1u, vl32);
            vint32m4_t vpar_i = __riscv_vreinterpret_v_u32m4_i32m4(vpar);
            vint32m4_t v2par = __riscv_vmul_vx_i32m4(vpar_i, 2, vl32);
            vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl32);
            vint32m4_t vsign = __riscv_vsub_vv_i32m4(vone, v2par, vl32);

            vint32m4_t vcontrib32 = __riscv_vmul_vv_i32m4(vvals, vsign, vl32);
            vint32m4_t vadj = __riscv_vsra_vx_i32m4(vvals, 31, vl32);
            vcontrib32 = __riscv_vadd_vv_i32m4(vcontrib32, vadj, vl32);

            vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);
            size_t vl64 = __riscv_vsetvl_e64m8((size_t)lane_count);
            vint64m8_t vcontrib64 = __riscv_vsext_vf2_i64m8(vcontrib32, vl64);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m8_i64m1(vcontrib64, zero, vl64);
            long long reduced = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

            if (reduced > bias) {
                ++count;
            }
        }

        int p = n - 2;
        while (p >= 0 && idx[p] >= idx[p + 1]) {
            --p;
        }
        if (p < 0) {
            break;
        }

        int q = n - 1;
        while (idx[q] <= idx[p]) {
            --q;
        }

        int tmp = idx[p];
        idx[p] = idx[q];
        idx[q] = tmp;

        int l = p + 1;
        int r = n - 1;
        while (l < r) {
            tmp = idx[l];
            idx[l] = idx[r];
            idx[r] = tmp;
            ++l;
            --r;
        }
    }

    return count / dup_factor;
}
