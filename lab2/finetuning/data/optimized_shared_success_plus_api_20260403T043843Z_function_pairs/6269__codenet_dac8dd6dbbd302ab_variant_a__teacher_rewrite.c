/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6269
 * Dataset record id: teacher::codenet_dac8dd6dbbd302ab_variant_a::whitelist_strict_v1
 * sample_id: codenet_dac8dd6dbbd302ab_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int compute_stride_hist_penalty(const unsigned char *a, int n, const unsigned char *b, int m, int stride, int clip) {
    int hist_a[256];
    int hist_b[256];

    for (int k = 0; k < 256; ++k) {
        hist_a[k] = 0;
        hist_b[k] = 0;
    }

    if (stride < 1) {
        stride = 1;
    }
    if (clip < 0) {
        clip = 0;
    }

    for (int i = 0; i < n; i += stride) {
        unsigned char v = *(a + i);
        if (((i / stride) & 1) != 0) {
            hist_a[v] += 2;
        } else {
            hist_a[v] += 1;
        }
    }

    for (int i = 0; i < m; i += stride) {
        unsigned char v = *(b + i);
        if (v >= '0' && v <= '9') {
            hist_b[v] += 3;
        } else {
            hist_b[v] += 1;
        }
    }

    int penalty = 0;
    for (int k = 0; k < 256; ++k) {
        int d = hist_a[k] - hist_b[k];
        if (d < 0) {
            d = -d;
        }
        if (d > clip) {
            penalty += clip + (d - clip) / 2;
        } else {
            penalty += d;
        }
    }

    return penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_stride_hist_penalty(const unsigned char *a, int n, const unsigned char *b, int m, int stride, int clip)
{
    int hist_a[256];
    int hist_b[256];

    for (int k = 0; k < 256; ++k) {
        hist_a[k] = 0;
        hist_b[k] = 0;
    }

    if (stride < 1) {
        stride = 1;
    }
    if (clip < 0) {
        clip = 0;
    }

    {
        int step = 0;
        for (int i = 0; i < n; i += stride, ++step) {
            unsigned char v = *(a + i);
            hist_a[v] += (step & 1) ? 2 : 1;
        }
    }

    for (int i = 0; i < m; i += stride) {
        unsigned char v = *(b + i);
        hist_b[v] += (v >= '0' && v <= '9') ? 3 : 1;
    }

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)256);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl0);
    vint32m1_t vacc = vzero;

    int k = 0;
    while (k < 256) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - k));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(hist_a + k), vl);
        vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(hist_b + k), vl);
        vint32m1_t vd = __riscv_vsub_vv_i32m1(va, vb, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vd, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vd, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vd, vneg, m_neg, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vabs, clip, vl);
        vint32m1_t vsub = __riscv_vsub_vx_i32m1(vabs, clip, vl);
        vint32m1_t vsub_pos = __riscv_vmax_vx_i32m1(vsub, 0, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vsub_pos, 1, vl);
        vint32m1_t vtmp = __riscv_vadd_vx_i32m1(vhalf, clip, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vabs, vtmp, m_gt, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        k += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl0);
    int penalty = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    return penalty;
}
