/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2659
 * Dataset record id: teacher::codenet_61898788a8c92782_variant_a::grounded_direct_v1
 * sample_id: codenet_61898788a8c92782_variant_a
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
long long selective_stride_score(const int *src, int n, int stride, int gate, int *state) {
    if (src == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        state[i] = 0;
    }

    long long score = 0;
    for (int i = 0; i < n; ++i) {
        int pivot = src[i];
        if (pivot >= gate) {
            state[i] = 1;
            score += (long long)pivot;

            int hop = stride + (i % stride);
            for (int j = i + hop; j < n; j += hop) {
                int v = *(src + j);
                if (v < pivot) {
                    state[j] = 2;
                    score += (long long)(pivot - v);
                } else if (state[j] == 0) {
                    state[j] = 3;
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long selective_stride_score(const int *src, int n, int stride, int gate, int *state)
{
    if (src == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(state + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    long long score = 0;

    for (int i = 0; i < n; ++i) {
        int pivot = src[i];
        if (pivot < gate) {
            continue;
        }

        state[i] = 1;
        score += (long long)pivot;

        int hop = stride + (i % stride);
        int j = i + hop;
        if (j >= n) {
            continue;
        }

        ptrdiff_t byte_stride = (ptrdiff_t)hop * (ptrdiff_t)sizeof(int);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (; j < n; ) {
            int remaining = ((n - 1 - j) / hop) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + j, byte_stride, vl);
            vint32m1_t vst = __riscv_vlse32_v_i32m1(state + j, byte_stride, vl);

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vsrc, pivot, vl);
            vint32m1_t vdiff32 = __riscv_vrsub_vx_i32m1(vsrc, pivot, vl);
            vint64m2_t vdiff64 = __riscv_vwadd_vx_i64m2(vdiff32, 0, vl);
            vsum = __riscv_vadd_vv_i64m2_m(m_lt, vsum, vdiff64, vl);

            vbool32_t m_eq0 = __riscv_vmseq_vx_i32m1_b32(vst, 0, vl);
            vbool32_t m_set3 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_lt, vl), m_eq0, vl);

            vint32m1_t vnew = __riscv_vmerge_vxm_i32m1(vst, 2, m_lt, vl);
            vnew = __riscv_vmerge_vxm_i32m1(vnew, 3, m_set3, vl);
            __riscv_vsse32_v_i32m1(state + j, byte_stride, vnew, vl);

            j += (int)(vl * (size_t)hop);
        }

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero1, vlmax);
        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred, 1);
        score += (long long)tmp[0];
    }

    return score;
}
