/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2604
 * Dataset record id: teacher::codenet_5eb4f7bf53f9da9c_variant_a::grounded_direct_v1
 * sample_id: codenet_5eb4f7bf53f9da9c_variant_a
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
int build_prime_prefix_and_stride_score(int limit, unsigned char *prime, int *prefix, int stride) {
    if (limit < 0 || stride <= 0 || prime == 0 || prefix == 0) {
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
        prefix[i] = 0;
    }

    prime[0] = 0;
    if (limit >= 1) {
        prime[1] = 0;
    }

    int score = 0;
    int stride_reduce = 0;

    for (int i = 2; i <= limit; ++i) {
        prefix[i] = prefix[i - 1];

        if (prime[i] == 0) {
            if ((i % stride) == 0) {
                score -= 1;
            }
            continue;
        }

        prefix[i] += 1;
        if ((i % stride) == 0) {
            stride_reduce += i;
        }

        score += ((i % stride) == 0) ? i : 1;

        for (int j = i + i; j <= limit; j += i) {
            if (prime[j]) {
                prime[j] = 0;
                if ((j % stride) == 0) {
                    score += (j / i);
                }
            } else if ((j % (stride + 1)) == 0) {
                score -= 1;
            }
        }
    }

    for (int p = 0; p <= limit; p += stride) {
        score += prefix[p];
    }

    return score + stride_reduce;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_prefix_and_stride_score(int limit, unsigned char *prime, int *prefix, int stride)
{
    if (limit < 0 || stride <= 0 || prime == 0 || prefix == 0) {
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        prime[i] = 1;
    }

    int total = limit + 1;
    int z = 0;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(z, vl);
        __riscv_vse32_v_i32m1(prefix + i, vz, vl);
        i += (int)vl;
    }

    prime[0] = 0;
    if (limit >= 1) {
        prime[1] = 0;
    }

    int score = 0;
    int stride_reduce = 0;

    for (int i = 2; i <= limit; ++i) {
        prefix[i] = prefix[i - 1];

        if (prime[i] == 0) {
            if ((i % stride) == 0) {
                score -= 1;
            }
            continue;
        }

        prefix[i] += 1;
        if ((i % stride) == 0) {
            stride_reduce += i;
        }

        score += ((i % stride) == 0) ? i : 1;

    for (int j = i + i; j <= limit; j += i) {
            if (prime[j]) {
                prime[j] = 0;
                if ((j % stride) == 0) {
                    score += (j / i);
                }
            } else if ((j % (stride + 1)) == 0) {
                score -= 1;
            }
        }
    }

    int count = limit / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    size_t done = 0;
    size_t vec_end = ((size_t)count / vl) * vl;
    int base_idx = 0;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    for (; done < vec_end; done += vl, base_idx += (int)vl * stride) {
        vint32m1_t vp = __riscv_vlse32_v_i32m1((const int32_t *)(prefix + base_idx), byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vp, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    score += __riscv_vmv_x_s_i32m1_i32(vres);

    for (; done < (size_t)count; ++done, base_idx += stride) {
        score += prefix[base_idx];
    }

    return score + stride_reduce;
}
