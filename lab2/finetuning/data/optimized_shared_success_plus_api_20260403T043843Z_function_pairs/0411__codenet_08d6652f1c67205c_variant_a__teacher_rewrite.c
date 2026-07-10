/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0411
 * Dataset record id: teacher::codenet_08d6652f1c67205c_variant_a::grounded_direct_v1
 * sample_id: codenet_08d6652f1c67205c_variant_a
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
int stride_mirror_reduce(const int *a, int n, int stride, int tolerance, int *best_energy)
{
    if (best_energy) {
        *best_energy = 0;
    }
    if (a == 0 || n <= 1) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    int best_span = 0;
    int best_sum = 0;
    int split = stride;

    while (split < n) {
        int left = split - stride;
        int right = split;
        int span = 0;
        int sum = 0;
        int slack = 0;

        while (left >= 0 && right < n) {
            int lv = *(a + left);
            int rv = *(a + right);
            int diff = lv - rv;

            if (diff < 0) {
                diff = -diff;
            }
            if (diff > tolerance + slack) {
                break;
            }

            span += 2;
            sum += lv + rv;

            if ((lv + rv) & 1) {
                sum -= 1;
            }

            if (diff == 0) {
                if (slack > 0) {
                    slack -= 1;
                }
            } else {
                slack += diff / 2 + 1;
            }

            left -= stride;
            right += stride;
        }

        if (span > best_span || (span == best_span && sum > best_sum)) {
            best_span = span;
            best_sum = sum;
        }

        split += stride;
    }

    if (best_energy) {
        *best_energy = best_sum;
    }
    return best_span;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_mirror_reduce(const int *a, int n, int stride, int tolerance, int *best_energy)
{
    if (best_energy) {
        *best_energy = 0;
    }
    if (a == 0 || n <= 1) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = 0;
    }

    int best_span = 0;
    int best_sum = 0;
    int num_splits = (n - 1) / stride;
    if (num_splits <= 0) {
        return 0;
    }

    int mid = (num_splits - 1) / 2;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i0 = mid; i0 >= 0;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(i0 + 1));
        size_t vl_init = vl;
        ptrdiff_t lane_byte_stride = -byte_stride;

        vint32m1_t span_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t sum_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t slack_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t active = __riscv_vmseq_vx_i32m1_b32(z, 0, vl);

        int left_base = i0 * stride;
        int right_base = (i0 + 1) * stride;
        int k = 0;

        for (;;) {
            while (vl > 0) {
                int i_last = i0 - (int)(vl - 1);
                int max_pairs_last = i_last + 1;
                if (k < max_pairs_last) {
                    break;
                }

                int32_t span_buf[vl];
                int32_t sum_buf[vl];
                __riscv_vse32_v_i32m1(span_buf, span_vec, vl);
                __riscv_vse32_v_i32m1(sum_buf, sum_vec, vl);

                do {
                    int span_last = (int)span_buf[vl - 1];
                    int sum_last = (int)sum_buf[vl - 1];
                    if (span_last > best_span || (span_last == best_span && sum_last > best_sum)) {
                        best_span = span_last;
                        best_sum = sum_last;
                    }
                    vl -= 1;
                    if (vl == 0) {
                        break;
                    }
                    i_last = i0 - (int)(vl - 1);
                    max_pairs_last = i_last + 1;
                } while (k >= max_pairs_last);

                if (vl == 0) {
                    break;
                }
                vl = __riscv_vsetvl_e32m1(vl);
            }

            if (vl == 0) {
                break;
            }

            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                int32_t span_buf[vl];
                int32_t sum_buf[vl];
                __riscv_vse32_v_i32m1(span_buf, span_vec, vl);
                __riscv_vse32_v_i32m1(sum_buf, sum_vec, vl);
                for (size_t lane = 0; lane < vl; ++lane) {
                    int span_val = (int)span_buf[lane];
                    int sum_val = (int)sum_buf[lane];
                    if (span_val > best_span || (span_val == best_span && sum_val > best_sum)) {
                        best_span = span_val;
                        best_sum = sum_val;
                    }
                }
                break;
            }

            vint32m1_t lv_vec =
                __riscv_vlse32_v_i32m1((const int32_t *)(a + left_base), lane_byte_stride, vl);
            vint32m1_t rv_vec =
                __riscv_vlse32_v_i32m1((const int32_t *)(a + right_base), lane_byte_stride, vl);

            vint32m1_t pair_sum = __riscv_vadd_vv_i32m1(lv_vec, rv_vec, vl);
            vint32m1_t diff = __riscv_vsub_vv_i32m1(lv_vec, rv_vec, vl);
            vbool32_t diff_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            diff = __riscv_vneg_v_i32m1_m(diff_neg, diff, vl);

            vint32m1_t thresh = __riscv_vadd_vx_i32m1(slack_vec, tolerance, vl);
            vbool32_t cond = __riscv_vmsle_vv_i32m1_b32(diff, thresh, vl);
            vbool32_t pass = __riscv_vmand_mm_b32(active, cond, vl);
            active = pass;

            span_vec = __riscv_vadd_vx_i32m1_m(pass, span_vec, 2, vl);

            vint32m1_t adj = __riscv_vand_vx_i32m1(pair_sum, -2, vl);
            sum_vec = __riscv_vadd_vv_i32m1_m(pass, sum_vec, adj, vl);

            vbool32_t diff_zero = __riscv_vmseq_vx_i32m1_b32(diff, 0, vl);
            vbool32_t diff_nzero = __riscv_vmsne_vx_i32m1_b32(diff, 0, vl);
            vbool32_t inc_mask = __riscv_vmand_mm_b32(pass, diff_nzero, vl);

            vint32m1_t diff_half = __riscv_vsra_vx_i32m1(diff, 1, vl);
            vint32m1_t inc = __riscv_vadd_vx_i32m1(diff_half, 1, vl);
            slack_vec = __riscv_vadd_vv_i32m1_m(inc_mask, slack_vec, inc, vl);

            vbool32_t slack_pos = __riscv_vmsgt_vx_i32m1_b32(slack_vec, 0, vl);
            vbool32_t dec_mask = __riscv_vmand_mm_b32(pass, diff_zero, vl);
            dec_mask = __riscv_vmand_mm_b32(dec_mask, slack_pos, vl);
            slack_vec = __riscv_vadd_vx_i32m1_m(dec_mask, slack_vec, -1, vl);

            left_base -= stride;
            right_base += stride;
            k += 1;
        }

        i0 -= (int)vl_init;
    }

    for (int i0 = mid + 1; i0 < num_splits;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(num_splits - i0));
        size_t vl_init = vl;
        ptrdiff_t lane_byte_stride = byte_stride;

        vint32m1_t span_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t sum_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t slack_vec = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t active = __riscv_vmseq_vx_i32m1_b32(z, 0, vl);

        int left_base = i0 * stride;
        int right_base = (i0 + 1) * stride;
        int k = 0;

        for (;;) {
            while (vl > 0) {
                int i_last = i0 + (int)(vl - 1);
                int max_pairs_last = num_splits - i_last;
                if (k < max_pairs_last) {
                    break;
                }

                int32_t span_buf[vl];
                int32_t sum_buf[vl];
                __riscv_vse32_v_i32m1(span_buf, span_vec, vl);
                __riscv_vse32_v_i32m1(sum_buf, sum_vec, vl);

                do {
                    int span_last = (int)span_buf[vl - 1];
                    int sum_last = (int)sum_buf[vl - 1];
                    if (span_last > best_span || (span_last == best_span && sum_last > best_sum)) {
                        best_span = span_last;
                        best_sum = sum_last;
                    }
                    vl -= 1;
                    if (vl == 0) {
                        break;
                    }
                    i_last = i0 + (int)(vl - 1);
                    max_pairs_last = num_splits - i_last;
                } while (k >= max_pairs_last);

                if (vl == 0) {
                    break;
                }
                vl = __riscv_vsetvl_e32m1(vl);
            }

            if (vl == 0) {
                break;
            }

            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                int32_t span_buf[vl];
                int32_t sum_buf[vl];
                __riscv_vse32_v_i32m1(span_buf, span_vec, vl);
                __riscv_vse32_v_i32m1(sum_buf, sum_vec, vl);
                for (size_t lane = 0; lane < vl; ++lane) {
                    int span_val = (int)span_buf[lane];
                    int sum_val = (int)sum_buf[lane];
                    if (span_val > best_span || (span_val == best_span && sum_val > best_sum)) {
                        best_span = span_val;
                        best_sum = sum_val;
                    }
                }
                break;
            }

            vint32m1_t lv_vec =
                __riscv_vlse32_v_i32m1((const int32_t *)(a + left_base), lane_byte_stride, vl);
            vint32m1_t rv_vec =
                __riscv_vlse32_v_i32m1((const int32_t *)(a + right_base), lane_byte_stride, vl);

            vint32m1_t pair_sum = __riscv_vadd_vv_i32m1(lv_vec, rv_vec, vl);
            vint32m1_t diff = __riscv_vsub_vv_i32m1(lv_vec, rv_vec, vl);
            vbool32_t diff_neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
            diff = __riscv_vneg_v_i32m1_m(diff_neg, diff, vl);

            vint32m1_t thresh = __riscv_vadd_vx_i32m1(slack_vec, tolerance, vl);
            vbool32_t cond = __riscv_vmsle_vv_i32m1_b32(diff, thresh, vl);
            vbool32_t pass = __riscv_vmand_mm_b32(active, cond, vl);
            active = pass;

            span_vec = __riscv_vadd_vx_i32m1_m(pass, span_vec, 2, vl);

            vint32m1_t adj = __riscv_vand_vx_i32m1(pair_sum, -2, vl);
            sum_vec = __riscv_vadd_vv_i32m1_m(pass, sum_vec, adj, vl);

            vbool32_t diff_zero = __riscv_vmseq_vx_i32m1_b32(diff, 0, vl);
            vbool32_t diff_nzero = __riscv_vmsne_vx_i32m1_b32(diff, 0, vl);
            vbool32_t inc_mask = __riscv_vmand_mm_b32(pass, diff_nzero, vl);

            vint32m1_t diff_half = __riscv_vsra_vx_i32m1(diff, 1, vl);
            vint32m1_t inc = __riscv_vadd_vx_i32m1(diff_half, 1, vl);
            slack_vec = __riscv_vadd_vv_i32m1_m(inc_mask, slack_vec, inc, vl);

            vbool32_t slack_pos = __riscv_vmsgt_vx_i32m1_b32(slack_vec, 0, vl);
            vbool32_t dec_mask = __riscv_vmand_mm_b32(pass, diff_zero, vl);
            dec_mask = __riscv_vmand_mm_b32(dec_mask, slack_pos, vl);
            slack_vec = __riscv_vadd_vx_i32m1_m(dec_mask, slack_vec, -1, vl);

            left_base -= stride;
            right_base += stride;
            k += 1;
        }

        i0 += (int)vl_init;
    }

    if (best_energy) {
        *best_energy = best_sum;
    }
    return best_span;
}
