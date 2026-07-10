/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3038
 * Dataset record id: teacher::codenet_711869a5bfdd4bec_variant_a::grounded_direct_v1
 * sample_id: codenet_711869a5bfdd4bec_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int summarize_strided_nonzero_runs(const int *nums, int nums_size, int stride, int min_len, int *run_metric, int metric_cap) {
    if (nums == 0 || run_metric == 0 || nums_size <= 0 || stride <= 0 || min_len <= 0 || metric_cap <= 0) {
        return 0;
    }

    int i = 0;
    int written = 0;
    int best = 0;
    int has_score = 0;

    while (i < nums_size) {
        while (i < nums_size && *(nums + i) == 0) {
            i += stride;
        }

        int run_len = 0;
        int abs_sum = 0;
        int penalty = 0;

        while (i < nums_size) {
            int v = *(nums + i);
            if (v == 0) {
                break;
            }

            if (v > 0) {
                abs_sum += v;
            } else {
                abs_sum -= v;
                penalty++;
            }

            run_len++;
            i += stride;
        }

        if (run_len >= min_len) {
            int score = abs_sum - penalty * (run_len / 2 + 1);

            if (written < metric_cap) {
                int prev = run_metric[written];
                if (score > prev) {
                    run_metric[written] = score;
                } else {
                    run_metric[written] = prev - ((prev - score) / 3);
                }
            }

            if (!has_score || score > best) {
                best = score;
                has_score = 1;
            }
            written++;
        }
    }

    return has_score ? best : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_nonzero_runs(const int *nums, int nums_size, int stride, int min_len, int *run_metric, int metric_cap)
{
    if (nums == 0 || run_metric == 0 || nums_size <= 0 || stride <= 0 || min_len <= 0 || metric_cap <= 0) {
        return 0;
    }

    int i = 0;
    int written = 0;
    int best = 0;
    int has_score = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (i < nums_size) {
        while (i < nums_size) {
            int rem = (nums_size - i + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(nums + i, byte_stride, vl);
            vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vs, 0, vl);
            long first = __riscv_vfirst_m_b32(mnz, vl);
            if (first >= 0) {
                i += (int)first * stride;
                break;
            }

            i += (int)vl * stride;
        }

        if (i >= nums_size) {
            break;
        }

        int run_len = 0;
        vint32m1_t abs_acc = vzero_max;
        vint32m1_t pen_acc = vzero_max;

        while (i < nums_size) {
            int rem = (nums_size - i + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(nums + i, byte_stride, vl);

            vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vs, 0, vl);
            long stop = __riscv_vfirst_m_b32(mzero, vl);
            size_t use_vl = (stop < 0) ? vl : (size_t)stop;
            if (use_vl == 0) {
                break;
            }

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, use_vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, use_vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vs, vneg, mneg, use_vl);

            abs_acc = __riscv_vadd_vv_i32m1(abs_acc, vabs, use_vl);
            vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero_max, 1, mneg, use_vl);
            pen_acc = __riscv_vadd_vv_i32m1(pen_acc, vone, use_vl);

            run_len += (int)use_vl;
            i += (int)use_vl * stride;

            if (stop >= 0) {
                break;
            }
        }

        if (run_len >= min_len) {
            vint32m1_t abs_red = __riscv_vredsum_vs_i32m1_i32m1(abs_acc, vzero_max, vlmax);
            vint32m1_t pen_red = __riscv_vredsum_vs_i32m1_i32m1(pen_acc, vzero_max, vlmax);

            int32_t buf[1];
            __riscv_vse32_v_i32m1(buf, abs_red, (size_t)1);
            int abs_sum = (int)buf[0];
            __riscv_vse32_v_i32m1(buf, pen_red, (size_t)1);
            int penalty = (int)buf[0];

            int score = abs_sum - penalty * (run_len / 2 + 1);

            if (written < metric_cap) {
                int prev = run_metric[written];
                if (score > prev) {
                    run_metric[written] = score;
                } else {
                    run_metric[written] = prev - ((prev - score) / 3);
                }
            }

            if (!has_score || score > best) {
                best = score;
                has_score = 1;
            }
            written++;
        }
    }

    return has_score ? best : 0;
}
