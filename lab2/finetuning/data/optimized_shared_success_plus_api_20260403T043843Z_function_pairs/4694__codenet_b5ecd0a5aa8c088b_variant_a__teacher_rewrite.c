/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4694
 * Dataset record id: teacher::codenet_b5ecd0a5aa8c088b_variant_a::grounded_direct_v1
 * sample_id: codenet_b5ecd0a5aa8c088b_variant_a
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
long long reduce_stride_penalty(const int *data, int n, int start, int stride, int pivot, int *above_pivot)
{
    if (data == 0 || above_pivot == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        *above_pivot = 0;
        return 0;
    }

    long long acc = 0;
    int hits = 0;
    int idx = start;

    while (idx < n) {
        int v = *(data + idx);
        if (v >= pivot) {
            acc += (long long)(v - pivot) * (idx + 1);
            hits++;
        } else {
            acc -= (long long)(pivot - v);
        }
        idx += stride;
    }

    *above_pivot = hits;
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_penalty(const int *data, int n, int start, int stride, int pivot, int *above_pivot)
{
    if (data == 0 || above_pivot == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        *above_pivot = 0;
        return 0;
    }

    int idx = start;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t remaining = (size_t)(((n - 1 - idx) / stride) + 1);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    if (vlmax > remaining) {
        vlmax = remaining;
    }

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vhits = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (remaining >= vlmax && vlmax != 0) {
        const size_t vl = vlmax;
        vint32m1_t v = __riscv_vlse32_v_i32m1(data + idx, byte_stride, vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vl);

        vint32m1_t vdiff32 = __riscv_vsub_vx_i32m1(v, pivot, vl);
        vint64m2_t vdiff64 = __riscv_vwadd_vx_i64m2(vdiff32, 0, vl);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vidx, (unsigned)stride, vl);
        vuint32m1_t vpos_u32 = __riscv_vadd_vx_u32m1(voff, (unsigned)idx, vl);
        vint32m1_t vpos32 = __riscv_vreinterpret_v_u32m1_i32m1(vpos_u32);
        vint64m2_t vpos64 = __riscv_vwadd_vx_i64m2(vpos32, 0, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, vdiff64, vl);
        vint64m2_t vprod = __riscv_vmul_vv_i64m2(vdiff64, vpos64, vl);
        vacc = __riscv_vadd_vv_i64m2_m(m_ge, vacc, vprod, vl);
        vhits = __riscv_vadd_vx_i32m1_m(m_ge, vhits, 1, vl);

        idx += (int)vl * stride;
        remaining -= vl;
    }

    long long acc = 0;
    int hits = 0;
    if (vlmax != 0) {
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred64 = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        long acc64 = 0;
        __riscv_vse64_v_i64m1(&acc64, vred64, 1);
        acc = (long long)acc64;

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred32 = __riscv_vredsum_vs_i32m1_i32m1(vhits, vzero32, vlmax);
        __riscv_vse32_v_i32m1(&hits, vred32, 1);
    }

    while (remaining != 0) {
        int v = *(data + idx);
        if (v >= pivot) {
            acc += (long long)(v - pivot) * (long long)(idx + 1);
            hits++;
        } else {
            acc -= (long long)(pivot - v);
        }
        idx += stride;
        remaining--;
    }

    *above_pivot = hits;
    return acc;
}
