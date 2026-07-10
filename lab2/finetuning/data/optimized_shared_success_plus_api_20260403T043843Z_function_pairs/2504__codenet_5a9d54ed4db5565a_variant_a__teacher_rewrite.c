/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2504
 * Dataset record id: teacher::codenet_5a9d54ed4db5565a_variant_a::grounded_direct_v1
 * sample_id: codenet_5a9d54ed4db5565a_variant_a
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
int count_strided_increasing_triplets(const int *arr, int n, int stride, int target, int *score_accum) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        if (score_accum) *score_accum = 0;
        return 0;
    }

    int count = 0;
    int score = 0;

    for (int i = 0; i < n; i += stride) {
        int a = *(arr + i);
        for (int j = i + stride; j < n; j += stride) {
            int b = *(arr + j);
            if (b <= a) {
                continue;
            }

            int partial = a + b;
            if (partial >= target) {
                continue;
            }

            for (int k = j + stride; k < n; k += stride) {
                int c = *(arr + k);
                if (c <= b) {
                    continue;
                }

                int s = partial + c;
                if (s == target) {
                    count++;
                    score += (c - a);
                }
            }
        }
    }

    if (score_accum) {
        *score_accum = score;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_increasing_triplets(const int *arr, int n, int stride, int target, int *score_accum)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        if (score_accum) {
            *score_accum = 0;
        }
        return 0;
    }

    int count = 0;
    int score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int a = arr[i];

        for (int j = i + stride; j < n; j += stride) {
            int b = arr[j];
            if (b <= a) {
                continue;
            }

            int partial = a + b;
            if (partial >= target) {
                continue;
            }

            int k0 = j + stride;
            if (k0 >= n) {
                continue;
            }

            int needed = target - partial;
            if (needed <= b) {
                continue;
            }

            int remaining = ((n - 1) - k0) / stride + 1;

            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vcount_acc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            int processed = 0;
            int limit = remaining - (int)vl;
            while (processed <= limit) {
                const int *base = arr + k0 + processed * stride;
                vint32m1_t vc = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vc, needed, vl);
                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                vcount_acc = __riscv_vadd_vv_i32m1(vcount_acc, vinc, vl);
                processed += (int)vl;
            }

            vint32m1_t vcount_red = __riscv_vredsum_vs_i32m1_i32m1(vcount_acc, vzero, vl);
            int matches = __riscv_vmv_x_s_i32m1_i32(vcount_red);

            for (; processed < remaining; ++processed) {
                int c = arr[k0 + processed * stride];
                if (c == needed) {
                    matches++;
                }
            }

            count += matches;
            score += matches * (needed - a);
        }
    }

    if (score_accum) {
        *score_accum = score;
    }
    return count;
}
