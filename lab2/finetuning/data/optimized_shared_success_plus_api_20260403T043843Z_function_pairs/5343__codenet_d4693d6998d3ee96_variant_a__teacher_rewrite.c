/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5343
 * Dataset record id: teacher::codenet_d4693d6998d3ee96_variant_a::grounded_direct_v1
 * sample_id: codenet_d4693d6998d3ee96_variant_a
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
int summarize_strided_top3(const int *arr, int n, int stride, int cutoff, int out_top3[3]) {
    if (out_top3 == 0) {
        return 0;
    }

    out_top3[0] = cutoff;
    out_top3[1] = cutoff;
    out_top3[2] = cutoff;

    if (arr == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    long long acc = 0;
    int used = 0;

    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);

        if (v >= cutoff) {
            if (v > out_top3[0]) {
                out_top3[2] = out_top3[1];
                out_top3[1] = out_top3[0];
                out_top3[0] = v;
            } else if (v > out_top3[1]) {
                out_top3[2] = out_top3[1];
                out_top3[1] = v;
            } else if (v > out_top3[2]) {
                out_top3[2] = v;
            }
        }

        if ((i / stride) % 2 == 0) {
            acc += (long long)v * (i + 1);
        } else {
            acc -= v;
        }

        used++;
    }

    return used > 0 ? (int)(acc / used) : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_top3(const int *arr, int n, int stride, int cutoff, int out_top3[3])
{
    if (out_top3 == 0) {
        return 0;
    }

    out_top3[0] = cutoff;
    out_top3[1] = cutoff;
    out_top3[2] = cutoff;

    if (arr == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int v = *(arr + i);
        if (v >= cutoff) {
            if (v > out_top3[0]) {
                out_top3[2] = out_top3[1];
                out_top3[1] = out_top3[0];
                out_top3[0] = v;
            } else if (v > out_top3[1]) {
                out_top3[2] = out_top3[1];
                out_top3[1] = v;
            } else if (v > out_top3[2]) {
                out_top3[2] = v;
            }
        }
    }

    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const int *base = arr + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        vuint32m1_t vstep1 = __riscv_vand_vx_u32m1(vstep, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vstep1, 0u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vstep1, 0u, vl);

        vuint32m1_t vi = __riscv_vmul_vx_u32m1(vstep, (uint32_t)stride, vl);
        vuint32m1_t vip1_u = __riscv_vadd_vx_u32m1(vi, 1u, vl);
        vint32m1_t vip1 = __riscv_vreinterpret_v_u32m1_i32m1(vip1_u);

        vacc = __riscv_vwmacc_vv_i64m2_m(m_even, vacc, v, vip1, vl);
        vacc = __riscv_vwmacc_vx_i64m2_m(m_odd, vacc, -1, v, vl);

        k += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl1);
    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl64);
    long long acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    return count > 0 ? (int)(acc / (long long)count) : 0;
}
