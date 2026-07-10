/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1932
 * Dataset record id: teacher::codenet_455badd7925ccd46_variant_a::grounded_direct_v1
 * sample_id: codenet_455badd7925ccd46_variant_a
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
int strided_window_score(const int *signal, int length, int delta, int limit, int stride, int *state) {
    int score = 0;
    if (!signal || length <= 0 || delta <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0, idx = 0; delta * i < limit && idx < length; ++i, idx += stride) {
        int w = delta * (i + 1);
        int sample = signal[idx];
        int mag = sample >= 0 ? sample : -sample;
        int contribution = w * w + mag * (delta + i);

        if (contribution > limit) {
            score += contribution - limit;
            if (state) {
                state[idx] = 1;
            }
        } else {
            score += contribution;
            if (state) {
                state[idx] = 0;
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_window_score(const int *signal, int length, int delta, int limit, int stride, int *state)
{
    if (!signal || length <= 0 || delta <= 0 || stride <= 0) {
        return 0;
    }

    int n_len = ((length - 1) / stride) + 1;
    int n_limit = 0;
    if (limit > 0) {
        n_limit = ((limit - 1) / delta) + 1;
    }
    int count = n_len < n_limit ? n_len : n_limit;
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    const int step = (int)vl;
    const int vec_count = (count / step) * step;

    vint32m1_t vscore = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
    const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

    for (int i = 0; i < vec_count; i += step) {
        ptrdiff_t base_off = (ptrdiff_t)i * (ptrdiff_t)stride;

        const vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(signal + base_off), byte_stride, vl);
        const vint32m1_t vi = __riscv_vadd_vx_i32m1(vid_i, i, vl);

        const vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        const vint32m1_t vmag = __riscv_vmax_vv_i32m1(vs, vneg, vl);

        const vint32m1_t vip1 = __riscv_vadd_vx_i32m1(vi, 1, vl);
        const vint32m1_t vw = __riscv_vmul_vx_i32m1(vip1, delta, vl);
        const vint32m1_t vw2 = __riscv_vmul_vv_i32m1(vw, vw, vl);

        const vint32m1_t vdi = __riscv_vadd_vx_i32m1(vi, delta, vl);
        const vint32m1_t vmag_term = __riscv_vmul_vv_i32m1(vmag, vdi, vl);
        const vint32m1_t vcontrib = __riscv_vadd_vv_i32m1(vw2, vmag_term, vl);

        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vcontrib, limit, vl);
        const vint32m1_t vpen = __riscv_vmerge_vxm_i32m1(vzero, limit, m_gt, vl);
        const vint32m1_t vaddend = __riscv_vsub_vv_i32m1(vcontrib, vpen, vl);

        vscore = __riscv_vadd_vv_i32m1(vscore, vaddend, vl);

        if (state) {
            const vint32m1_t vstate = __riscv_vmerge_vxm_i32m1(vzero, 1, m_gt, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(state + base_off), byte_stride, vstate, vl);
        }
    }

    int score = 0;
    if (vec_count) {
        const size_t vl1 = __riscv_vsetvl_e32m1(1);
        const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);
        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vscore, vzero1, vl);
        __riscv_vse32_v_i32m1(&score, red, vl1);
    }

    for (int i = vec_count; i < count; ++i) {
        int sample = signal[i * stride];
        int w = delta * (i + 1);
        int mag = sample >= 0 ? sample : -sample;
        int contribution = w * w + mag * (delta + i);

        if (contribution > limit) {
            score += contribution - limit;
            if (state) {
                state[i * stride] = 1;
            }
        } else {
            score += contribution;
            if (state) {
                state[i * stride] = 0;
            }
        }
    }

    return score;
}
