/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0522
 * Dataset record id: teacher::codenet_106c86b5c2b7d024_variant_a::grounded_direct_v1
 * sample_id: codenet_106c86b5c2b7d024_variant_a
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
long long summarize_peak_stride_segment(const int *arr, int n, int stride, int threshold, int *best_start, int *best_len) {
    int chosen_start = -1;
    int chosen_len = 0;
    long long chosen_sum = 0;

    if (arr == 0 || n <= 0 || stride <= 0) {
        if (best_start) *best_start = -1;
        if (best_len) *best_len = 0;
        return 0;
    }

    for (int base = 0; base < stride && base < n; ++base) {
        int i = base;
        while (i < n) {
            if (arr[i] >= threshold) {
                int run_start = i;
                int run_len = 0;
                long long run_sum = 0;

                while (i < n && arr[i] >= threshold) {
                    run_sum += (long long)arr[i];
                    ++run_len;
                    i += stride;
                }

                if (run_len > chosen_len || (run_len == chosen_len && run_sum > chosen_sum)) {
                    chosen_len = run_len;
                    chosen_sum = run_sum;
                    chosen_start = run_start;
                }
            } else {
                i += stride;
            }
        }
    }

    if (best_start) *best_start = chosen_start;
    if (best_len) *best_len = chosen_len;
    return chosen_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long summarize_peak_stride_segment(const int *arr, int n, int stride, int threshold, int *best_start, int *best_len)
{
    int chosen_start = -1;
    int chosen_len = 0;
    long long chosen_sum = 0;

    if (arr == 0 || n <= 0 || stride <= 0) {
        if (best_start) {
            *best_start = -1;
        }
        if (best_len) {
            *best_len = 0;
        }
        return 0;
    }

    long byte_stride = (long)stride * (long)sizeof(int);
    int all_true = (threshold == (-2147483647 - 1));
    int cmp_rhs = all_true ? 0 : (threshold - 1);

    for (int base = 0; base < stride && base < n; ++base) {
        int seq_len = ((n - 1 - base) / stride) + 1;
        if (all_true) {
            long long run_sum = 0;
            int processed = 0;
            while (processed < seq_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(seq_len - processed));
                const int *chunk_ptr = arr + base + processed * stride;
                vint32m1_t v = __riscv_vlse32_v_i32m1(chunk_ptr, byte_stride, vl);

                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(v64, vzero, vl);
                long partial = 0;
                __riscv_vse64_v_i64m1(&partial, vsum, 1);
                run_sum += (long long)partial;

                processed += (int)vl;
            }

            if (seq_len > chosen_len || (seq_len == chosen_len && run_sum > chosen_sum)) {
                chosen_len = seq_len;
                chosen_sum = run_sum;
                chosen_start = base;
            }
            continue;
        }

        int processed = 0;
        while (processed < seq_len) {
            while (processed < seq_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(seq_len - processed));
                const int *chunk_ptr = arr + base + processed * stride;
                vint32m1_t vvals = __riscv_vlse32_v_i32m1(chunk_ptr, byte_stride, vl);
                vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(vvals, cmp_rhs, vl);
                long first = __riscv_vfirst_m_b32(mask, vl);
                if (first < 0) {
                    processed += (int)vl;
                    continue;
                }
                processed += (int)first;
                break;
            }

            if (processed >= seq_len) {
                break;
            }

            int run_start_k = processed;
            int run_len = 0;
            long long run_sum = 0;

            while (processed < seq_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(seq_len - processed));
                const int *chunk_ptr = arr + base + processed * stride;
                vint32m1_t vvals = __riscv_vlse32_v_i32m1(chunk_ptr, byte_stride, vl);
                vbool32_t mask = __riscv_vmsgt_vx_i32m1_b32(vvals, cmp_rhs, vl);

                long trues = __riscv_vcpop_m_b32(mask, vl);
                if (trues == (long)vl) {
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vvals, vl);
                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(v64, vzero, vl);
                    long partial = 0;
                    __riscv_vse64_v_i64m1(&partial, vsum, 1);
                    run_sum += (long long)partial;

                    run_len += (int)vl;
                    processed += (int)vl;
                } else {
                    vbool32_t inv = __riscv_vmnot_m_b32(mask, vl);
                    long first_false = __riscv_vfirst_m_b32(inv, vl);
                    if (first_false < 0) {
                        first_false = (long)vl;
                    }
                    if (first_false > 0) {
                        size_t vl2 = __riscv_vsetvl_e32m1((size_t)first_false);
                        vint32m1_t vprefix = __riscv_vlse32_v_i32m1(chunk_ptr, byte_stride, vl2);
                        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vprefix, vl2);
                        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(v64, vzero, vl2);
                        long partial = 0;
                        __riscv_vse64_v_i64m1(&partial, vsum, 1);
                        run_sum += (long long)partial;

                        run_len += (int)vl2;
                        processed += (int)vl2;
                    }
                    break;
                }
            }

            int run_start = base + run_start_k * stride;
            if (run_len > chosen_len || (run_len == chosen_len && run_sum > chosen_sum)) {
                chosen_len = run_len;
                chosen_sum = run_sum;
                chosen_start = run_start;
            }

            if (processed < seq_len) {
                processed += 1;
            }
        }
    }

    if (best_start) {
        *best_start = chosen_start;
    }
    if (best_len) {
        *best_len = chosen_len;
    }

    return chosen_sum;
}
