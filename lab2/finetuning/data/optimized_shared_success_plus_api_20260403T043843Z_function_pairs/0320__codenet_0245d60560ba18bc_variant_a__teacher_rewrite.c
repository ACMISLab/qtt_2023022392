/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0320
 * Dataset record id: teacher::codenet_0245d60560ba18bc_variant_a::grounded_direct_v1
 * sample_id: codenet_0245d60560ba18bc_variant_a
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
int strided_conditional_reduce(const int *x, int n, int stride, int *state, int lanes, int pivot)
{
    int i;
    int reduced = 0;

    if (n <= 0 || stride <= 0 || lanes <= 0) {
        return 0;
    }

    for (i = 0; i < n; i += stride) {
        int lane = (i / stride) % lanes;
        int v = *(x + i);
        int old = state[lane];

        if (v > pivot) {
            state[lane] = old + (v - pivot);
        } else if ((v & 1) == 0) {
            state[lane] = old - (pivot - v);
        } else {
            state[lane] = old ^ (v + lane);
        }

        reduced += state[lane] - old;
    }

    for (i = 0; i < lanes; ++i) {
        int next = state[(i + 1) % lanes];
        state[i] = (state[i] ^ next) + (reduced > 0 ? i : -i);
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_reduce(const int *x, int n, int stride, int *state, int lanes, int pivot)
{
    int i;
    int reduced = 0;

    if (n <= 0 || stride <= 0 || lanes <= 0) {
        return 0;
    }

    {
        int count = (n - 1) / stride + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (i = 0; i < count; ) {
            int lane0 = i % lanes;
            int chunk_max = lanes - lane0;
            int rem = count - i;
            if (chunk_max > rem) {
                chunk_max = rem;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk_max);
            vint32m1_t vx = __riscv_vlse32_v_i32m1(x + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

            vint32m1_t vold = __riscv_vle32_v_i32m1(state + lane0, vl);

            vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
            vint32m1_t vlane = __riscv_vadd_vx_i32m1(__riscv_vreinterpret_v_u32m1_i32m1(vid_u), lane0, vl);

            vint32m1_t vadd = __riscv_vadd_vv_i32m1(vold, __riscv_vsub_vx_i32m1(vx, pivot, vl), vl);
            vint32m1_t vxor = __riscv_vxor_vv_i32m1(vold, __riscv_vadd_vv_i32m1(vx, vlane, vl), vl);

            vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vx, pivot, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vx, 1, vl), 0, vl);
            vbool32_t m_special = __riscv_vmand_mm_b32(m_le, m_odd, vl);

            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vadd, vxor, m_special, vl);
            __riscv_vse32_v_i32m1(state + lane0, vnew, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vnew, vold, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vdiff, vzero, vl);
            reduced += __riscv_vmv_x_s_i32m1_i32(vred);

            i += (int)vl;
        }
    }

    for (i = 0; i < lanes; ++i) {
        int next = state[(i + 1) % lanes];
        state[i] = (state[i] ^ next) + (reduced > 0 ? i : -i);
    }

    return reduced;
}
