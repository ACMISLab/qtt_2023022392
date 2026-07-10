/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2779
 * Dataset record id: teacher::codenet_665cf460ca7994fa_variant_a::grounded_direct_v1
 * sample_id: codenet_665cf460ca7994fa_variant_a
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
int merge_term_streams_strided(const float *a_coef, const int *a_pow, int a_len,
                               const float *b_coef, const int *b_pow, int b_len,
                               float *out_coef, int *out_pow, int out_cap,
                               int out_stride, float prune_eps, float *l1_norm) {
    int i = 0;
    int j = 0;
    int k = 0;
    float acc = 0.0f;

    if (a_len < 0 || b_len < 0 || out_cap < 0 || out_stride <= 0 || out_coef == 0 || out_pow == 0) {
        return -1;
    }
    if ((a_len > 0 && (a_coef == 0 || a_pow == 0)) || (b_len > 0 && (b_coef == 0 || b_pow == 0))) {
        return -1;
    }

    while ((i < a_len || j < b_len) && k < out_cap) {
        int p;
        float c;

        if (i < a_len && j < b_len) {
            if (a_pow[i] == b_pow[j]) {
                p = a_pow[i];
                c = a_coef[i] + b_coef[j];
                ++i;
                ++j;
            } else if (a_pow[i] < b_pow[j]) {
                p = a_pow[i];
                c = a_coef[i];
                ++i;
            } else {
                p = b_pow[j];
                c = b_coef[j];
                ++j;
            }
        } else if (i < a_len) {
            p = a_pow[i];
            c = a_coef[i];
            ++i;
        } else {
            p = b_pow[j];
            c = b_coef[j];
            ++j;
        }

        if ((p & 1) != 0) {
            c *= 0.5f;
        }

        if (c > prune_eps || c < -prune_eps) {
            out_pow[k] = p;
            out_coef[k * out_stride] = c;
            acc += (c >= 0.0f) ? c : -c;
            ++k;
        }
    }

    if (l1_norm != 0) {
        *l1_norm = acc;
    }
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_term_streams_strided(const float *a_coef, const int *a_pow, int a_len,
                               const float *b_coef, const int *b_pow, int b_len,
                               float *out_coef, int *out_pow, int out_cap,
                               int out_stride, float prune_eps, float *l1_norm)
{
    int i = 0;
    int j = 0;
    int k = 0;

    enum { CHUNK = 256 };
    int pow_buf[CHUNK];
    float coef_buf[CHUNK];

    if (a_len < 0 || b_len < 0 || out_cap < 0 || out_stride <= 0 || out_coef == 0 || out_pow == 0) {
        return -1;
    }
    if ((a_len > 0 && (a_coef == 0 || a_pow == 0)) || (b_len > 0 && (b_coef == 0 || b_pow == 0))) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while ((i < a_len || j < b_len) && k < out_cap) {
        int n = 0;

        while (n < CHUNK && (i < a_len || j < b_len)) {
            int p;
            float c;

            if (i < a_len && j < b_len) {
                int ap = a_pow[i];
                int bp = b_pow[j];
                if (ap == bp) {
                    p = ap;
                    c = a_coef[i] + b_coef[j];
                    ++i;
                    ++j;
                } else if (ap < bp) {
                    p = ap;
                    c = a_coef[i];
                    ++i;
                } else {
                    p = bp;
                    c = b_coef[j];
                    ++j;
                }
            } else if (i < a_len) {
                p = a_pow[i];
                c = a_coef[i];
                ++i;
            } else {
                p = b_pow[j];
                c = b_coef[j];
                ++j;
            }

            pow_buf[n] = p;
            coef_buf[n] = c;
            ++n;
        }

        int t = 0;
        while (t < n && k < out_cap) {
            size_t rem = (size_t)(out_cap - k);
            size_t avl = (size_t)(n - t);
            if (avl > rem) {
                avl = rem;
            }
            size_t vl = __riscv_vsetvl_e32m1(avl);

            vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(pow_buf + t), vl);
            vfloat32m1_t vc = __riscv_vle32_v_f32m1(coef_buf + t, vl);

            vint32m1_t vodd = __riscv_vand_vx_i32m1(vp, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
            vc = __riscv_vfmul_vf_f32m1_m(m_odd, vc, 0.5f, vl);

            vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vc, vl);
            vbool32_t m_keep = __riscv_vmfgt_vf_f32m1_b32(vabs, prune_eps, vl);
            size_t keep = __riscv_vcpop_m_b32(m_keep, vl);

            if (keep != 0) {
                vint32m1_t vp_packed = __riscv_vcompress_vm_i32m1(vp, m_keep, vl);
                vfloat32m1_t vc_packed = __riscv_vcompress_vm_f32m1(vc, m_keep, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_pow + k), vp_packed, keep);

                ptrdiff_t stride_bytes = (ptrdiff_t)out_stride * (ptrdiff_t)sizeof(float);
                __riscv_vsse32_v_f32m1(out_coef + (size_t)k * (size_t)out_stride, stride_bytes, vc_packed, keep);

                if (l1_norm != 0) {
                    vacc = __riscv_vfadd_vv_f32m1_m(m_keep, vacc, vabs, vl);
                }

                k += (int)keep;
            }

            t += (int)vl;
        }
    }

    if (l1_norm != 0) {
        float acc = 0.0f;
        float buf[vlmax];
        __riscv_vse32_v_f32m1(buf, vacc, vlmax);
        for (size_t u = 0; u < vlmax; ++u) {
            acc += buf[u];
        }
        *l1_norm = acc;
    }

    return k;
}
