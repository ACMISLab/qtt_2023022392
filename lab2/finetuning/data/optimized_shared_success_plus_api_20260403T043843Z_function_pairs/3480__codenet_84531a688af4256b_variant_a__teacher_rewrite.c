/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3480
 * Dataset record id: teacher::codenet_84531a688af4256b_variant_a::grounded_direct_v1
 * sample_id: codenet_84531a688af4256b_variant_a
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
int count_strided_threshold_runs(const int *data, int n, int stride, int run_len, int threshold, int *run_score) {
    if (data == 0 || run_score == 0 || n <= 0 || stride <= 0 || run_len <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        run_score[i] = 0;
    }

    int count = 0;
    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int sum = 0;
        int len = 0;

        for (int i = offset; i < n; i += stride) {
            int v = *(data + i);
            sum += v;
            ++len;

            if (len > run_len) {
                int out_idx = i - run_len * stride;
                sum -= *(data + out_idx);
                len = run_len;
            }

            if (len == run_len) {
                int score = sum;
                if (v < 0) {
                    score += (-v) / 2;
                }
                if (score >= threshold) {
                    run_score[i] = score;
                    ++count;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_threshold_runs(const int *data, int n, int stride, int run_len, int threshold, int *run_score)
{
    if (data == 0 || run_score == 0 || n <= 0 || stride <= 0 || run_len <= 0) {
        return 0;
    }

    if (stride < 2 || n < 2) {
        for (int i = 0; i < n; ++i) {
            run_score[i] = 0;
        }

        int count = 0;
        for (int offset = 0; offset < stride && offset < n; ++offset) {
            int sum = 0;
            int len = 0;

            for (int i = offset; i < n; i += stride) {
                int v = data[i];
                sum += v;
                ++len;

                if (len > run_len) {
                    int out_idx = i - run_len * stride;
                    sum -= data[out_idx];
                    len = run_len;
                }

                if (len == run_len) {
                    int score = sum;
                    if (v < 0) {
                        score += (-v) / 2;
                    }
                    if (score >= threshold) {
                        run_score[i] = score;
                        ++count;
                    }
                }
            }
        }

        return count;
    }

    int max_off = stride;
    if (max_off > n) {
        max_off = n;
    }

    int total_count = 0;

    for (int off_base = 0; off_base < max_off; ) {
        size_t vl_group = __riscv_vsetvl_e32m1((size_t)(max_off - off_base));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_group);
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl_group);

        for (int t = 0;; ++t) {
            ptrdiff_t base = (ptrdiff_t)t * (ptrdiff_t)stride + off_base;
            if (base >= n) {
                break;
            }

            int remaining = n - (int)base;
            size_t vl = vl_group;
            if ((size_t)remaining < vl) {
                vl = __riscv_vsetvl_e32m1((size_t)remaining);
            }

            const int32_t *pcur = (const int32_t *)(data + base);
            vint32m1_t vcur = __riscv_vle32_v_i32m1(pcur, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vcur, vl);

            if (t >= run_len) {
                ptrdiff_t out_base = base - (ptrdiff_t)run_len * (ptrdiff_t)stride;
                const int32_t *pout = (const int32_t *)(data + out_base);
                vint32m1_t vout = __riscv_vle32_v_i32m1(pout, vl);
                vsum = __riscv_vsub_vv_i32m1(vsum, vout, vl);
            }

            int32_t *pdst = (int32_t *)(run_score + base);
            if (t + 1 >= run_len) {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vcur, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vcur, vl);
                vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vneg, 1, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vzero, vhalf, mneg, vl);

                vint32m1_t vscore = __riscv_vadd_vv_i32m1(vsum, vadj, vl);
                vbool32_t mpass = __riscv_vmsge_vx_i32m1_b32(vscore, threshold, vl);
                vint32m1_t vout_score = __riscv_vmerge_vvm_i32m1(vzero, vscore, mpass, vl);
                __riscv_vse32_v_i32m1(pdst, vout_score, vl);

                vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(vzero, vones, mpass, vl);
                vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vl);
            } else {
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(pdst, vzero, vl);
            }
        }

        vint32m1_t vcount_red = __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vl_group), vl_group);
        total_count += __riscv_vmv_x_s_i32m1_i32(vcount_red);

        off_base += (int)vl_group;
    }

    return total_count;
}
