/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1346
 * Dataset record id: teacher::codenet_3044eda6af7b04ef_variant_a::grounded_direct_v1
 * sample_id: codenet_3044eda6af7b04ef_variant_a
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
int stride_window_reduce_update(const int *src, int *dst, int n, int seed_t, int stride) {
    if (!src || !dst || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    int running_sum = 0;
    int updates = 0;

    for (int i = 0; i < n; i += stride) {
        int t = seed_t - (i % 23);

        int j_begin = t - 18;
        if (j_begin < 0) j_begin = 0;
        int j_end = t;
        if (j_end > 9) j_end = 9;

        for (int j = j_begin; j <= j_end; ++j) {
            t -= j;

            int k_begin = t - 9;
            if (k_begin < 0) k_begin = 0;
            int k_end = t;
            if (k_end > 9) k_end = 9;

            int base = i + j;
            for (int k = k_begin; k <= k_end; ++k) {
                int idx = base + k * stride;
                while (idx >= n) idx -= n;

                int v = src[idx];
                if (((v ^ (j + k)) & 1) != 0) {
                    running_sum += v;
                } else {
                    running_sum -= v;
                }

                if (running_sum > dst[idx]) {
                    dst[idx] = running_sum;
                } else {
                    dst[idx] += (v >> 1);
                }

                updates++;
            }

            t += j;
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_reduce_update(const int *src, int *dst, int n, int seed_t, int stride)
{
    if (!src || !dst || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int running_sum = 0;
    int updates = 0;

    for (int i = 0; i < n; i += stride) {
        int t0 = seed_t - (i % 23);

        int j_begin = t0 - 18;
        if (j_begin < 0) j_begin = 0;
        int j_end = t0;
        if (j_end > 9) j_end = 9;

        for (int j = j_begin; j <= j_end; ++j) {
            int t = t0 - j;

            int k_begin = t - 9;
            if (k_begin < 0) k_begin = 0;
            int k_end = t;
            if (k_end > 9) k_end = 9;

            int base = i + j;
            int base_mod = base;
            while (base_mod >= n) base_mod -= n;

            int k = k_begin;
            while (k <= k_end) {
                int idx0 = base_mod + k * stride;
                while (idx0 >= n) idx0 -= n;

                int remaining = k_end - k + 1;
                int max_no_wrap;
                {
                    int span = (n - 1) - idx0;
                    if (span < 0) span = 0;
                    max_no_wrap = span / stride + 1;
                    if (max_no_wrap < 1) max_no_wrap = 1;
                }
                int count = remaining < max_no_wrap ? remaining : max_no_wrap;

                for (int kk = 0; kk < count; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - kk));
                    int idx_start = idx0 + kk * stride;

                    vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src32 + idx_start, byte_stride, vl);
                    vint32m1_t vdst = __riscv_vlse32_v_i32m1(dst32 + idx_start, byte_stride, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);
                    vint32m1_t vjk = __riscv_vadd_vx_i32m1(vid_i, (int32_t)(j + k + kk), vl);

                    vint32m1_t vx = __riscv_vxor_vv_i32m1(vsrc, vjk, vl);
                    vbool32_t madd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vx, 1, vl), 0, vl);

                    vint32m1_t vdelta =
                        __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(vsrc, vl), vsrc, madd, vl);

                    vint32m1_t vprefix = vdelta;
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    for (size_t off = 1; off < vl; off <<= 1) {
                        vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vprefix, off, vl);
                        vprefix = __riscv_vadd_vv_i32m1(vprefix, vshift, vl);
                    }

                    vint32m1_t vrun = __riscv_vadd_vx_i32m1(vprefix, (int32_t)running_sum, vl);

                    vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vrun, vdst, vl);
                    vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vsrc, 1, vl);
                    vint32m1_t vaddh = __riscv_vadd_vv_i32m1(vdst, vhalf, vl);
                    vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vaddh, vrun, mgt, vl);
                    __riscv_vsse32_v_i32m1(dst32 + idx_start, byte_stride, vout, vl);

                    running_sum = (int)__riscv_vmv_x_s_i32m1_i32(
                        __riscv_vslidedown_vx_i32m1(vrun, (size_t)(vl - 1), vl));
                    updates += (int)vl;

                    kk += (int)vl;
                }

                k += count;
            }
        }
    }

    return updates;
}
