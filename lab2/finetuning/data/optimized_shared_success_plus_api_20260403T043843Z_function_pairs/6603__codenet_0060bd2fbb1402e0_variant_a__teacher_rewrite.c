/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6603
 * Dataset record id: teacher::codenet_0060bd2fbb1402e0_variant_a::grounded_direct_v1
 * sample_id: codenet_0060bd2fbb1402e0_variant_a
 * split: val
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
int strided_quad_histogram_score(const int *a, const int *b, const int *c, const int *d,
                                 int n, int stride, int *hist, int hist_len) {
    if (!a || !b || !c || !d || !hist || n <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int h = 0; h < hist_len; ++h) {
        hist[h] = 0;
    }

    int sum_reduce = 0;
    int step_id = 0;

    for (int i = 0; i < n; i += stride, ++step_id) {
        int total = a[i] + b[i] + c[i] + d[i];
        int mag = (total < 0) ? -total : total;
        int idx = mag % hist_len;

        hist[idx] += 1;
        sum_reduce += total;

        if ((step_id & 1) == 0) {
            int idx_next = (idx + stride) % hist_len;
            hist[idx_next] += (total > 0);
        } else if (total < 0) {
            int idx_prev = (idx + hist_len - 1) % hist_len;
            hist[idx_prev] += 1;
        }
    }

    int weighted = 0;
    for (int i = 0; i < hist_len; ++i) {
        weighted += hist[i] * (i + 1);
    }

    return weighted + sum_reduce;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_quad_histogram_score(const int *a, const int *b, const int *c, const int *d, int n, int stride, int *hist, int hist_len)
{
    if (!a || !b || !c || !d || !hist || n <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int h = 0; h < hist_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - h));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(hist + h, vzero, vl);
        h += (int)vl;
    }

    int sum_reduce = 0;
    int step_id = 0;

    for (int i = 0; i < n; i += stride, ++step_id) {
        int total = a[i] + b[i] + c[i] + d[i];
        int mag = (total < 0) ? -total : total;
        int idx = mag % hist_len;

        hist[idx] += 1;
        sum_reduce += total;

        if ((step_id & 1) == 0) {
            int idx_next = (idx + stride) % hist_len;
            hist[idx_next] += (total > 0);
        } else if (total < 0) {
            int idx_prev = (idx + hist_len - 1) % hist_len;
            hist[idx_prev] += 1;
        }
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 0; i < hist_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - i));
        vuint32m1_t vhist = __riscv_vle32_v_u32m1((const uint32_t *)(hist + i), vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)i + 1u, vl);
        vuint32m1_t vprod = __riscv_vmul_vv_u32m1(vhist, vid, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vprod, vl);
        i += (int)vl;
    }

    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vinit, vlmax);
    int weighted = (int)__riscv_vmv_x_s_u32m1_u32(vsum);

    return weighted + sum_reduce;
}
