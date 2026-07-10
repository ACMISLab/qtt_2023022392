/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2380
 * Dataset record id: teacher::codenet_564ed530c4a839f7_variant_a::grounded_direct_v1
 * sample_id: codenet_564ed530c4a839f7_variant_a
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
int extract_prime_stride_reduce(const int *src, int n, int stride, int *prime_out, int *composite_score) {
    if (n <= 0 || stride <= 0) {
        *composite_score = 0;
        return 0;
    }

    int out_count = 0;
    int score = 0;

    for (int i = 0; i < n; ++i) {
        const int *p = src + (long long)i * stride;
        int v = *p;

        if (v < 2) {
            score += (v < 0) ? -v : v;
            continue;
        }

        int is_composite = 0;
        for (int d = 2; (long long)d * d <= (long long)v; ++d) {
            if (v % d == 0) {
                is_composite = 1;
                break;
            }
        }

        if (!is_composite) {
            prime_out[out_count++] = v;
        } else {
            score += v / 2;
            if ((v & 1) == 0 && out_count > 0) {
                prime_out[out_count - 1] += 1;
            }
        }
    }

    *composite_score = score;
    return out_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int extract_prime_stride_reduce(const int *src, int n, int stride, int *prime_out, int *composite_score)
{
    if (n <= 0 || stride <= 0) {
        *composite_score = 0;
        return 0;
    }

    int out_count = 0;
    int score = 0;

    for (int i = 0; i < n; ++i) {
        const int *p = src + (long long)i * (long long)stride;
        int v = *p;

        if (v < 2) {
            score += (v < 0) ? -v : v;
            continue;
        }

        int is_composite = 0;
        if (v > 3) {
            if ((v & 1) == 0) {
                is_composite = 1;
            } else {
                const int max_d = (int)__builtin_sqrt((double)v);
                for (int d = 3; d <= max_d; ) {
                    const size_t remaining = (size_t)((max_d - d) / 2 + 1);
                    const size_t vl = __riscv_vsetvl_e32m1(remaining);

                    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    const vuint32m1_t offs = __riscv_vsll_vx_u32m1(vid, 1, vl);
                    const vuint32m1_t divs = __riscv_vadd_vx_u32m1(offs, (unsigned)d, vl);
                    const vuint32m1_t vv = __riscv_vmv_v_x_u32m1((unsigned)v, vl);

                    const vuint32m1_t rem = __riscv_vremu_vv_u32m1(vv, divs, vl);
                    const vbool32_t m0 = __riscv_vmseq_vx_u32m1_b32(rem, 0, vl);
                    if (__riscv_vfirst_m_b32(m0, vl) >= 0) {
                        is_composite = 1;
                        break;
                    }

                    d += (int)(vl * 2);
                }
            }
        }

        if (!is_composite) {
            prime_out[out_count++] = v;
        } else {
            score += v / 2;
            if ((v & 1) == 0 && out_count > 0) {
                prime_out[out_count - 1] += 1;
            }
        }
    }

    *composite_score = score;
    return out_count;
}
