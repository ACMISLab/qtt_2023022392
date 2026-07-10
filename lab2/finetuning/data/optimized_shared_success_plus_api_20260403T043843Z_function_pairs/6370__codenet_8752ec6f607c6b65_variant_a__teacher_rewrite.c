/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6370
 * Dataset record id: teacher::codenet_8752ec6f607c6b65_variant_a::skeleton_first_v1
 * sample_id: codenet_8752ec6f607c6b65_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
float stride_split_cond_reduce(const float *input, int n, int stride, float gate, float *tail_buffer, int tail_capacity, int *tail_len)
{
    if (input == 0 || tail_buffer == 0 || tail_len == 0 || n <= 0 || stride <= 0 || tail_capacity < 0) {
        if (tail_len != 0) {
            *tail_len = 0;
        }
        return 0.0f;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 1 < n) {
        slow += 1;
        fast += 2;
    }
    if (fast < n) {
        slow += 1;
    }

    int i = 0;
    int out = 0;
    float sum = 0.0f;
    while (i < n) {
        float v = input[i * stride];
        if (i < slow) {
            sum += v;
        } else if (v > gate) {
            float adjusted = v - gate;
            if (out < tail_capacity) {
                tail_buffer[out] = adjusted;
                out += 1;
            }
            sum += adjusted;
        } else {
            sum -= 0.25f * v;
        }
        i += 1;
    }

    *tail_len = out;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float stride_split_cond_reduce(const float *input, int n, int stride, float gate, float *tail_buffer, int tail_capacity, int *tail_len)
{
    if (input == 0 || tail_buffer == 0 || tail_len == 0 || n <= 0 || stride <= 0 || tail_capacity < 0) {
        if (tail_len != 0) {
            *tail_len = 0;
        }
        return 0.0f;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 1 < n) {
        slow += 1;
        fast += 2;
    }
    if (fast < n) {
        slow += 1;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    int out = 0;

    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const float *base = input + (ptrdiff_t)i * (ptrdiff_t)stride;

        const vfloat32m1_t v_in = __riscv_vlse32_v_f32m1(base, byte_stride, vl);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vabs_idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

        const vbool32_t m_slow = __riscv_vmsltu_vx_u32m1_b32(vabs_idx, (unsigned)slow, vl);
        const vbool32_t m_tail = __riscv_vmnot_m_b32(m_slow, vl);

        const vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(v_in, gate, vl);
        const vbool32_t m_sel = __riscv_vmand_mm_b32(m_tail, m_gt, vl);
        const vbool32_t m_else = __riscv_vmand_mm_b32(m_tail, __riscv_vmnot_m_b32(m_gt, vl), vl);

        vsum = __riscv_vfadd_vv_f32m1_m(m_slow, vsum, v_in, vl);

        const vfloat32m1_t v_adjusted = __riscv_vfsub_vf_f32m1(v_in, gate, vl);
        vsum = __riscv_vfadd_vv_f32m1_m(m_sel, vsum, v_adjusted, vl);

        const vfloat32m1_t v_neg_quarter = __riscv_vfmul_vf_f32m1(v_in, -0.25f, vl);
        vsum = __riscv_vfadd_vv_f32m1_m(m_else, vsum, v_neg_quarter, vl);

        const size_t count = (size_t)__riscv_vcpop_m_b32(m_sel, vl);
        if (count != 0 && out < tail_capacity) {
            size_t store_count = count;
            const size_t avail = (size_t)(tail_capacity - out);
            if (store_count > avail) {
                store_count = avail;
            }

            if (store_count != 0) {
                const vfloat32m1_t vpacked = __riscv_vcompress_vm_f32m1(v_adjusted, m_sel, vl);
                __riscv_vse32_v_f32m1(tail_buffer + out, vpacked, store_count);
                out += (int)store_count;
            }
        }

        i += (int)vl;
    }

    *tail_len = out;

    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    const vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}
