/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5121
 * Dataset record id: teacher::codenet_c9278534b8fb92ac_variant_a::grounded_direct_v1
 * sample_id: codenet_c9278534b8fb92ac_variant_a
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
int count_strided_k_sum_matches(const int *arr, int n, int stride, int k, int target, int *first_match_indices)
{
    if (arr == 0 || n <= 0 || stride <= 0 || k <= 0 || k > 32) {
        return 0;
    }

    int m = (n + stride - 1) / stride;
    if (k > m) {
        return 0;
    }

    int next_pos[32];
    int chosen_pos[32];
    int level = 0;
    int running_sum = 0;
    int matches = 0;
    int saved_first = 0;

    next_pos[0] = 0;

    while (level >= 0) {
        int max_pos = m - (k - level);
        if (next_pos[level] > max_pos) {
            if (level == 0) {
                break;
            }
            level--;
            running_sum -= arr[chosen_pos[level] * stride];
            next_pos[level] = chosen_pos[level] + 1;
            continue;
        }

        int pos = next_pos[level];
        chosen_pos[level] = pos;
        running_sum += arr[pos * stride];

        if (level == k - 1) {
            if (running_sum == target) {
                matches++;
                if (!saved_first && first_match_indices != 0) {
                    for (int t = 0; t < k; ++t) {
                        first_match_indices[t] = chosen_pos[t] * stride;
                    }
                    saved_first = 1;
                }
            }
            running_sum -= arr[pos * stride];
            next_pos[level] = pos + 1;
        } else {
            level++;
            next_pos[level] = pos + 1;
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum_matches(const int *arr, int n, int stride, int k, int target, int *first_match_indices)
{
    if (arr == 0 || n <= 0 || stride <= 0 || k <= 0 || k > 32) {
        return 0;
    }

    int m = (n + stride - 1) / stride;
    if (k > m) {
        return 0;
    }

    int next_pos[32];
    int chosen_pos[32];
    int level = 0;
    int running_sum = 0;
    int matches = 0;
    int saved_first = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    next_pos[0] = 0;

    while (level >= 0) {
        int max_pos = m - (k - level);
        if (next_pos[level] > max_pos) {
            if (level == 0) {
                break;
            }
            level--;
            running_sum -= arr[chosen_pos[level] * stride];
            next_pos[level] = chosen_pos[level] + 1;
            continue;
        }

        if (level == k - 1) {
            int start = next_pos[level];
            int count = max_pos - start + 1;
            int done = 0;
            int need = target - running_sum;
            vint32m1_t vcnt = vzero;

            while (done < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                vint32m1_t vals = __riscv_vlse32_v_i32m1(arr + (start + done) * stride, byte_stride, vl);
                vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vals, need, vl);

                if (!saved_first && first_match_indices != 0) {
                    long first = __riscv_vfirst_m_b32(m_eq, vl);
                    if (first >= 0) {
                        for (int t = 0; t < k - 1; ++t) {
                            first_match_indices[t] = chosen_pos[t] * stride;
                        }
                        first_match_indices[k - 1] = (start + done + (int)first) * stride;
                        saved_first = 1;
                    }
                }

                vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero, vone, m_eq, vl);
                vcnt = __riscv_vadd_vv_i32m1(vcnt, vincr, vl);

                done += (int)vl;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
            int scan_matches = 0;
            __riscv_vse32_v_i32m1(&scan_matches, red, 1);
            matches += scan_matches;

            next_pos[level] = max_pos + 1;
            continue;
        }

        int pos = next_pos[level];
        chosen_pos[level] = pos;
        running_sum += arr[pos * stride];
        level++;
        next_pos[level] = pos + 1;
    }

    return matches;
}
