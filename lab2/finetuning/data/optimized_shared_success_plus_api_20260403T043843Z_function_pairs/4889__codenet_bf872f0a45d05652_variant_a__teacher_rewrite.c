/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4889
 * Dataset record id: teacher::codenet_bf872f0a45d05652_variant_a::grounded_direct_v1
 * sample_id: codenet_bf872f0a45d05652_variant_a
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
int count_strided_quadruple_matches(const int *arr, int len, int stride, int target, int *bucket, int bucket_len) {
    int matches = 0;
    if (!arr || !bucket || len <= 0 || stride <= 0 || bucket_len <= 0) {
        return 0;
    }

    for (int i = 0; i < bucket_len; ++i) {
        bucket[i] = 0;
    }

    for (int i = 0; i < len; i += stride) {
        int ai = *(arr + i);
        for (int j = i + stride; j < len; j += stride) {
            int pair_sum = ai + *(arr + j);
            for (int k = j + stride; k < len; k += stride) {
                int tri_sum = pair_sum + *(arr + k);
                for (int t = k + stride; t < len; t += stride) {
                    int total = tri_sum + *(arr + t);
                    int b = ((i / stride) + (j / stride) + (k / stride) + (t / stride)) % bucket_len;
                    if (total == target) {
                        ++matches;
                        bucket[b] += 2;
                    } else if (total < target) {
                        bucket[b] += 1;
                    } else {
                        bucket[b] -= 1;
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_matches(const int *arr, int len, int stride, int target, int *bucket, int bucket_len)
{
    int matches = 0;
    if (!arr || !bucket || len <= 0 || stride <= 0 || bucket_len <= 0) {
        return 0;
    }

    int n = (len + stride - 1) / stride;
    int bi = 0;
    while (bi < bucket_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bucket_len - bi));
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bucket + bi), z, vl);
        bi += (int)vl;
    }

    for (int p = 0; p < n; ++p) {
        int ai = *(arr + p * stride);
        for (int q = p + 1; q < n; ++q) {
            int pair_sum = ai + *(arr + q * stride);
            for (int r = q + 1; r < n; ++r) {
                int tri_sum = pair_sum + *(arr + r * stride);
                for (int s = r + 1; s < n; ++s) {
                    int total = tri_sum + *(arr + s * stride);
                    int b = (p + q + r + s) % bucket_len;
                    if (total == target) {
                        ++matches;
                        bucket[b] += 2;
                    } else if (total < target) {
                        bucket[b] += 1;
                    } else {
                        bucket[b] -= 1;
                    }
                }
            }
        }
    }

    return matches;
}
