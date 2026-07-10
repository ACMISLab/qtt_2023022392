/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7220
 * Dataset record id: teacher::codenet_21c8a61483e7402a_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_21c8a61483e7402a_variant_a
 * split: val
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
int count_strided_quadruple_hits(const int *data, int block_len, int target, int stride, int *score, int score_len)
{
    int hit_count = 0;
    int i, j, k, t;
    const int *a;
    const int *b;
    const int *c;
    const int *d;

    if (data == 0 || block_len <= 0 || stride <= 0) {
        return 0;
    }
    if (score_len < 0) {
        score_len = 0;
    }

    a = data;
    b = data + block_len;
    c = data + 2 * block_len;
    d = data + 3 * block_len;

    for (i = 0; i < block_len; i += stride) {
        int ai = a[i];
        for (j = 0; j < block_len; j += stride) {
            int ab = ai + b[j];
            for (k = 0; k < block_len; k += stride) {
                int abc = ab + c[k];
                for (t = 0; t < block_len; t += stride) {
                    int sum = abc + d[t];
                    if (sum == target) {
                        hit_count += 1;
                        if (score != 0 && score_len > 0) {
                            int idx = (i + 3 * j + 5 * k + 7 * t) % score_len;
                            score[idx] += 1;
                        }
                    } else if (score != 0 && score_len > 0 && sum > target) {
                        int idx = (i + j + k + t) % score_len;
                        score[idx] -= 1;
                    }
                }
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_hits(const int *data, int block_len, int target, int stride, int *score, int score_len)
{
    int hit_count = 0;

    if (data == 0 || block_len <= 0 || stride <= 0) {
        return 0;
    }
    if (score_len < 0) {
        score_len = 0;
    }

    const int score_enabled = (score != 0 && score_len > 0);

    const int *a = data;
    const int *b = data + block_len;
    const int *c = data + 2 * block_len;
    const int *d = data + 3 * block_len;

    const int count_t = (block_len - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < block_len; i += stride) {
        const int ai = a[i];
        for (int j = 0; j < block_len; j += stride) {
            const int ab = ai + b[j];
            for (int k = 0; k < block_len; k += stride) {
                const int abc = ab + c[k];

                if (!score_enabled) {
                    int p = 0;
                    while (p < count_t) {
                        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count_t - p));
                        vint32m1_t vd;
                        if (stride == 1) {
                            vd = __riscv_vle32_v_i32m1(d + p, vl);
                        } else {
                            vd = __riscv_vlse32_v_i32m1(d + (ptrdiff_t)p * (ptrdiff_t)stride, byte_stride, vl);
                        }
                        const vint32m1_t vsum = __riscv_vadd_vx_i32m1(vd, abc, vl);
                        const vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                        hit_count += (int)__riscv_vcpop_m_b32(meq, vl);
                        p += (int)vl;
                    }
                } else {
                    for (int t = 0; t < block_len; t += stride) {
                        const int sum = abc + d[t];
                        if (sum == target) {
                            hit_count += 1;
                            const int idx = (i + 3 * j + 5 * k + 7 * t) % score_len;
                            score[idx] += 1;
                        } else if (sum > target) {
                            const int idx = (i + j + k + t) % score_len;
                            score[idx] -= 1;
                        }
                    }
                }
            }
        }
    }

    return hit_count;
}
