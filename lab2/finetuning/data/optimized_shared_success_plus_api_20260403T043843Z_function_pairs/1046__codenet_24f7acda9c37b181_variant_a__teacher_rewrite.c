/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1046
 * Dataset record id: teacher::codenet_24f7acda9c37b181_variant_a::grounded_direct_v1
 * sample_id: codenet_24f7acda9c37b181_variant_a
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
int stride_threshold_compact(const int *src, int n, int stride, int threshold, int *state, long long *weighted_sum)
{
    if (n <= 0) {
        if (weighted_sum) {
            *weighted_sum = 0;
        }
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int kept = 0;
    long long sum = 0;

    for (int i = 0; i < n; ++i) {
        state[i] = 0;
    }

    for (int i = 0; i < n; ++i) {
        int v = src[i];
        if (v >= threshold) {
            state[i] = v - threshold;
            ++kept;

            for (int j = i + stride; j < n; j += stride) {
                if (src[j] <= v) {
                    state[j] -= 1;
                } else {
                    state[j] += src[j] - v;
                }
            }
        } else {
            state[i] = threshold - v;
        }
    }

    for (int i = 0; i < n; ++i) {
        if (state[i] > 0) {
            sum += (long long)state[i] * (i + 1);
        }
    }

    if (weighted_sum) {
        *weighted_sum = sum;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_threshold_compact(const int *src, int n, int stride, int threshold, int *state, long long *weighted_sum)
{
    if (n <= 0) {
        if (weighted_sum) {
            *weighted_sum = 0;
        }
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int kept = 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(state + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int v = src[i];
        if (v >= threshold) {
            state[i] = v - threshold;
            ++kept;

            int start = i + stride;
            if (start < n) {
                int remaining = n - start;
                int count = (remaining - 1) / stride + 1;
                int done = 0;
                long stride_bytes = (long)stride * (long)sizeof(int);

                while (done < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                    const int *src_ptr = src + start + done * stride;
                    int *state_ptr = state + start + done * stride;

                    vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src_ptr, stride_bytes, vl);
                    vint32m1_t vstate = __riscv_vlse32_v_i32m1(state_ptr, stride_bytes, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vsrc, v, vl);
                    vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsrc, v, vl);
                    vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vdiff, __riscv_vmv_v_x_i32m1(-1, vl), m_le, vl);
                    vstate = __riscv_vadd_vv_i32m1(vstate, vdelta, vl);
                    __riscv_vsse32_v_i32m1(state_ptr, stride_bytes, vstate, vl);

                    done += (int)vl;
                }
            }
        } else {
            state[i] = threshold - v;
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs = __riscv_vle32_v_i32m1(state + i, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vs_pos =
            __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vs, m_pos, vl);

        vuint32m1_t voffs = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(voffs, (unsigned int)(i + 1), vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vs_pos, vidx, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
        i += (int)vl;
    }

    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl64);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);
    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    if (weighted_sum) {
        *weighted_sum = sum;
    }
    return kept;
}
