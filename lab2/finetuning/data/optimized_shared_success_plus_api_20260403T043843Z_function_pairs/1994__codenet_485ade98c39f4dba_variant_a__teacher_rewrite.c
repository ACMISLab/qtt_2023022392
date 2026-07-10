/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1994
 * Dataset record id: teacher::codenet_485ade98c39f4dba_variant_a::grounded_direct_v1
 * sample_id: codenet_485ade98c39f4dba_variant_a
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
int fib_block_stride_update(const float *src, float *dst, int n, int stride, float threshold, float alpha, float *accum_out) {
    if (!src || !dst || !accum_out || n <= 0 || stride <= 0) {
        return 0;
    }

    if (alpha < 0.0f) {
        alpha = 0.0f;
    } else if (alpha > 1.0f) {
        alpha = 1.0f;
    }

    int prev = 0;
    int curr = 1;
    int span = 1;
    while (span < n && span > 0) {
        prev = curr;
        curr = span;
        span = prev + curr;
    }

    int i = 0;
    int updated = 0;
    float acc = 0.0f;

    while (i < n) {
        int block = (prev > 0) ? prev : 1;
        int end = i + block;
        if (end > n) {
            end = n;
        }

        while (i < end) {
            int idx = i * stride;
            float x = src[idx];
            float y = dst[idx];

            if (x >= threshold) {
                float mixed = y + alpha * (x - y);
                dst[idx] = mixed;
                acc += x;
                updated++;
            } else {
                float penalized = y - (threshold - x) * (1.0f - alpha);
                dst[idx] = penalized;
                acc -= (threshold - x);
            }
            i++;
        }

        int next = curr - prev;
        curr = prev;
        prev = next;
        if (prev <= 0) {
            prev = 1;
        }
    }

    *accum_out = acc;
    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fib_block_stride_update(const float *src, float *dst, int n, int stride, float threshold, float alpha, float *accum_out)
{
    if (!src || !dst || !accum_out || n <= 0 || stride <= 0) {
        return 0;
    }

    if (alpha < 0.0f) {
        alpha = 0.0f;
    } else if (alpha > 1.0f) {
        alpha = 1.0f;
    }

    int prev = 0;
    int curr = 1;
    int span = 1;
    while (span < n && span > 0) {
        prev = curr;
        curr = span;
        span = prev + curr;
    }

    int i = 0;
    int updated_scalar = 0;
    float acc_scalar = 0.0f;
    const float one_minus_alpha = 1.0f - alpha;
    const long byte_stride = (long)stride * (long)sizeof(float);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vuint32m1_t vupdated = __riscv_vmv_v_x_u32m1(0, vlmax);

    while (i < n) {
        int block = (prev > 0) ? prev : 1;
        int end = i + block;
        if (end > n) {
            end = n;
        }

        while (i < end) {
            int rem = end - i;
            if ((size_t)rem >= vlmax) {
                const float *src_base = src + (long long)i * (long long)stride;
                float *dst_base = dst + (long long)i * (long long)stride;

                vfloat32m1_t xv = __riscv_vlse32_v_f32m1(src_base, byte_stride, vlmax);
                vfloat32m1_t yv = __riscv_vlse32_v_f32m1(dst_base, byte_stride, vlmax);

                vbool32_t m_upd = __riscv_vmfge_vf_f32m1_b32(xv, threshold, vlmax);

                vfloat32m1_t x_minus_y = __riscv_vfsub_vv_f32m1(xv, yv, vlmax);
                vfloat32m1_t mixed_v = __riscv_vfadd_vv_f32m1(
                    yv, __riscv_vfmul_vf_f32m1(x_minus_y, alpha, vlmax), vlmax);

                vfloat32m1_t x_minus_threshold = __riscv_vfsub_vf_f32m1(xv, threshold, vlmax);
                vfloat32m1_t penalized_v = __riscv_vfadd_vv_f32m1(
                    yv, __riscv_vfmul_vf_f32m1(x_minus_threshold, one_minus_alpha, vlmax), vlmax);

                vfloat32m1_t out_v = __riscv_vmerge_vvm_f32m1(penalized_v, mixed_v, m_upd, vlmax);
                __riscv_vsse32_v_f32m1(dst_base, byte_stride, out_v, vlmax);

                vupdated = __riscv_vadd_vx_u32m1_mu(m_upd, vupdated, vupdated, 1, vlmax);

                vfloat32m1_t contrib = xv;
                vbool32_t m_not = __riscv_vmnot_m_b32(m_upd, vlmax);
                contrib = __riscv_vfsub_vf_f32m1_mu(m_not, contrib, contrib, threshold, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, contrib, vlmax);

                i += (int)vlmax;
            } else {
                long long idx = (long long)i * (long long)stride;
                float x = src[idx];
                float y = dst[idx];

                if (x >= threshold) {
                    float mixed = y + alpha * (x - y);
                    dst[idx] = mixed;
                    acc_scalar += x;
                    updated_scalar++;
                } else {
                    float penalized = y - (threshold - x) * one_minus_alpha;
                    dst[idx] = penalized;
                    acc_scalar -= (threshold - x);
                }
                i++;
            }
        }

        int next = curr - prev;
        curr = prev;
        prev = next;
        if (prev <= 0) {
            prev = 1;
        }
    }

    vfloat32m1_t zf = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    float acc_vec = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(vacc, zf, vlmax));

    vuint32m1_t zu = __riscv_vmv_v_x_u32m1(0, 1);
    uint32_t updated_vec =
        __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(vupdated, zu, vlmax));

    float acc = acc_scalar + acc_vec;
    int updated = updated_scalar + (int)updated_vec;
    *accum_out = acc;
    return updated;
}
