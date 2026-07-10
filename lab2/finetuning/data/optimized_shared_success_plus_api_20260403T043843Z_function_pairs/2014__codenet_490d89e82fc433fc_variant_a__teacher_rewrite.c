/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2014
 * Dataset record id: teacher::codenet_490d89e82fc433fc_variant_a::grounded_direct_v1
 * sample_id: codenet_490d89e82fc433fc_variant_a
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
int fold_text_pairs_into_bins(const char *text, int *bins, int bin_count, int stride)
{
    int i;
    int total = 0;
    int value = 0;
    int sign = 1;
    int in_number = 0;
    int have_left = 0;
    int left = 0;
    int pair_index = 0;

    if (text == 0 || bins == 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; ; ++i) {
        char ch = text[i];

        if (ch >= '0' && ch <= '9') {
            value = value * 10 + (ch - '0');
            in_number = 1;
        } else if (ch == '-' && in_number == 0) {
            sign = -1;
        } else {
            if (in_number) {
                int current = sign * value;

                if (have_left == 0) {
                    left = current;
                    have_left = 1;
                } else {
                    int pair_sum = left + current;
                    int idx = (pair_index * stride) % bin_count;
                    int *slot = bins + idx;

                    if (pair_sum >= 0) {
                        *slot += pair_sum;
                    } else {
                        *slot -= pair_sum;
                    }

                    total += pair_sum;
                    pair_index++;
                    have_left = 0;
                }

                value = 0;
                sign = 1;
                in_number = 0;
            } else {
                sign = 1;
            }

            if (ch == '\0') {
                break;
            }
        }
    }

    if (have_left) {
        int idx = (pair_index * stride) % bin_count;
        bins[idx] += left;
        total += left;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fold_text_pairs_into_bins(const char *text, int *bins, int bin_count, int stride)
{
    int i;
    int value = 0;
    int sign = 1;
    int in_number = 0;
    int have_left = 0;
    int left = 0;

    int idx_current = 0;
    int step;
    const int chunk_cap = 256;
    int left_chunk[256];
    int right_chunk[256];
    int chunk_count = 0;

    if (text == 0 || bins == 0 || bin_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    step = stride % bin_count;

    const size_t vl_acc = __riscv_vsetvl_e32m1((size_t)chunk_cap);
    vint32m1_t vtotal_acc = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t vabs_acc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    for (i = 0; ; ++i) {
        char ch = text[i];

        if (ch >= '0' && ch <= '9') {
            value = value * 10 + (ch - '0');
            in_number = 1;
        } else if (ch == '-' && in_number == 0) {
            sign = -1;
        } else {
            if (in_number) {
                int current = sign * value;

                if (have_left == 0) {
                    left = current;
                    have_left = 1;
                } else {
                    left_chunk[chunk_count] = left;
                    right_chunk[chunk_count] = current;
                    chunk_count++;
                    have_left = 0;

                    if (chunk_count == chunk_cap) {
                        int pos = 0;
                        while (pos < chunk_count) {
                            if (step == 0) {
                                size_t vl = __riscv_vsetvl_e32m1((size_t)(chunk_count - pos));
                                vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(left_chunk + pos), vl);
                                vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(right_chunk + pos), vl);
                                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlhs, vrhs, vl);

                                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
                                vint32m1_t vneg = __riscv_vneg_v_i32m1(vsum, vl);
                                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vsum, vneg, m_neg, vl);

                                vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vsum, vl);
                                vabs_acc = __riscv_vadd_vv_i32m1(vabs_acc, vabs, vl);

                                pos += (int)vl;
                                continue;
                            }

                            {
                                int remain = chunk_count - pos;
                                int max_no_wrap = 1 + (bin_count - 1 - idx_current) / step;
                                int avl = (remain < max_no_wrap) ? remain : max_no_wrap;
                                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
                                size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
                                vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(left_chunk + pos), vl);
                                vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(right_chunk + pos), vl);
                                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlhs, vrhs, vl);
                                vint32m1_t vbin = __riscv_vlse32_v_i32m1((const int32_t *)(bins + idx_current), byte_stride, vl);

                                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
                                vint32m1_t vneg = __riscv_vneg_v_i32m1(vsum, vl);
                                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vsum, vneg, m_neg, vl);

                                vbin = __riscv_vadd_vv_i32m1(vbin, vabs, vl);
                                __riscv_vsse32_v_i32m1((int32_t *)(bins + idx_current), byte_stride, vbin, vl);

                                vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vsum, vl);

                                pos += (int)vl;
                                idx_current = (idx_current + (int)(((long long)vl * (long long)step) % bin_count)) % bin_count;
                            }
                        }
                        chunk_count = 0;
                    }
                }

                value = 0;
                sign = 1;
                in_number = 0;
            } else {
                sign = 1;
            }

            if (ch == '\0') {
                break;
            }
        }
    }

    if (chunk_count > 0) {
        int pos = 0;
        while (pos < chunk_count) {
            if (step == 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(chunk_count - pos));
                vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(left_chunk + pos), vl);
                vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(right_chunk + pos), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlhs, vrhs, vl);

                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vsum, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vsum, vneg, m_neg, vl);

                vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vsum, vl);
                vabs_acc = __riscv_vadd_vv_i32m1(vabs_acc, vabs, vl);

                pos += (int)vl;
                continue;
            }

            {
                int remain = chunk_count - pos;
                int max_no_wrap = 1 + (bin_count - 1 - idx_current) / step;
                int avl = (remain < max_no_wrap) ? remain : max_no_wrap;
                ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
                size_t vl = __riscv_vsetvl_e32m1((size_t)avl);
                vint32m1_t vlhs = __riscv_vle32_v_i32m1((const int32_t *)(left_chunk + pos), vl);
                vint32m1_t vrhs = __riscv_vle32_v_i32m1((const int32_t *)(right_chunk + pos), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlhs, vrhs, vl);
                vint32m1_t vbin = __riscv_vlse32_v_i32m1((const int32_t *)(bins + idx_current), byte_stride, vl);

                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vsum, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vsum, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vsum, vneg, m_neg, vl);

                vbin = __riscv_vadd_vv_i32m1(vbin, vabs, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(bins + idx_current), byte_stride, vbin, vl);

                vtotal_acc = __riscv_vadd_vv_i32m1(vtotal_acc, vsum, vl);

                pos += (int)vl;
                idx_current = (idx_current + (int)(((long long)vl * (long long)step) % bin_count)) % bin_count;
            }
        }
    }

    {
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal_acc, vacc, vl_acc);
        int total = (int)__riscv_vmv_x_s_i32m1_i32(vred);

        if (step == 0) {
            vacc = __riscv_vmv_v_x_i32m1(0, vl_acc);
            vred = __riscv_vredsum_vs_i32m1_i32m1(vabs_acc, vacc, vl_acc);
            bins[0] += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }

        if (have_left) {
            bins[idx_current] += left;
            total += left;
        }

        return total;
    }

    if (have_left) {
        bins[idx_current] += left;
    }

    return 0;
}
