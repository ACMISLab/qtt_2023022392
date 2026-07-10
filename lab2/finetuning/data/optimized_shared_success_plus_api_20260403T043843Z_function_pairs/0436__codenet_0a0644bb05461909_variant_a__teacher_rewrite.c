/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0436
 * Dataset record id: teacher::codenet_0a0644bb05461909_variant_a::grounded_direct_v1
 * sample_id: codenet_0a0644bb05461909_variant_a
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
int bucket_insertion_stride_reduce(const int *data, int n, int stride, int bucket_len, int *scratch, int *bucket_score)
{
    if (data == 0 || scratch == 0 || bucket_score == 0 || n <= 0 || stride <= 0 || bucket_len <= 0) {
        return 0;
    }

    int nbucket = (n + bucket_len - 1) / bucket_len;
    int total = 0;

    for (int b = 0; b < nbucket; ++b) {
        int start = b * bucket_len;
        int count = n - start;
        if (count > bucket_len) {
            count = bucket_len;
        }

        for (int j = 0; j < count; ++j) {
            scratch[j] = *(data + (start + j) * stride);
        }

        for (int j = 1; j < count; ++j) {
            int key = scratch[j];
            int k = j - 1;
            while (k >= 0 && scratch[k] > key) {
                scratch[k + 1] = scratch[k];
                --k;
            }
            scratch[k + 1] = key;
        }

        int local = 0;
        for (int j = 0; j < count; ++j) {
            if ((j & 1) == 0) {
                local += scratch[j];
            } else {
                local -= scratch[j];
            }

            if (j > 0 && scratch[j] - scratch[j - 1] > 3) {
                local += scratch[j] - scratch[j - 1];
            }
        }

        if (local < 0) {
            bucket_score[b] = -local;
            total += (-local) / 2;
        } else {
            bucket_score[b] = local;
            total += local;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bucket_insertion_stride_reduce(const int *data, int n, int stride, int bucket_len, int *scratch, int *bucket_score)
{
    if (data == 0 || scratch == 0 || bucket_score == 0 || n <= 0 || stride <= 0 || bucket_len <= 0) {
        return 0;
    }

    int nbucket = (n + bucket_len - 1) / bucket_len;
    int total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int b = 0; b < nbucket; ++b) {
        int start = b * bucket_len;
        int count = n - start;
        if (count > bucket_len) {
            count = bucket_len;
        }

        int j = 0;
        while (j < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
            vint32m1_t v = __riscv_vlse32_v_i32m1(data + (start + j) * stride, byte_stride, vl);
            __riscv_vse32_v_i32m1(scratch + j, v, vl);
            j += (int)vl;
        }

        for (int k = 1; k < count; ++k) {
            int key = scratch[k];
            int i = k - 1;
            while (i >= 0 && scratch[i] > key) {
                scratch[i + 1] = scratch[i];
                --i;
            }
            scratch[i + 1] = key;
        }

        int sum_even = 0;
        int sum_odd = 0;
        ptrdiff_t pair_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

        int neven = (count + 1) >> 1;
        int nodd = count >> 1;

        int e = 0;
        while (e < neven) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(neven - e));
            vint32m1_t v = __riscv_vlse32_v_i32m1(scratch + 2 * e, pair_stride, vl);

            size_t cur_vl = vl;
            vint32m1_t acc = v;
            while (cur_vl > 1) {
                size_t half = (cur_vl + 1) >> 1;
                vint32m1_t other = __riscv_vslidedown_vx_i32m1(acc, (long)half, cur_vl);
                acc = __riscv_vadd_vv_i32m1(acc, other, cur_vl);
                cur_vl = half;
            }
            sum_even += __riscv_vmv_x_s_i32m1_i32(acc);
            e += (int)vl;
        }

        int o = 0;
        while (o < nodd) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nodd - o));
            vint32m1_t v = __riscv_vlse32_v_i32m1(scratch + 1 + 2 * o, pair_stride, vl);

            size_t cur_vl = vl;
            vint32m1_t acc = v;
            while (cur_vl > 1) {
                size_t half = (cur_vl + 1) >> 1;
                vint32m1_t other = __riscv_vslidedown_vx_i32m1(acc, (long)half, cur_vl);
                acc = __riscv_vadd_vv_i32m1(acc, other, cur_vl);
                cur_vl = half;
            }
            sum_odd += __riscv_vmv_x_s_i32m1_i32(acc);
            o += (int)vl;
        }

        int diff_sum = 0;
        int pos = 1;
        while (pos < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - pos));
            vint32m1_t cur = __riscv_vle32_v_i32m1(scratch + pos, vl);
            vint32m1_t prev = __riscv_vle32_v_i32m1(scratch + pos - 1, vl);
            vint32m1_t diff = __riscv_vsub_vv_i32m1(cur, prev, vl);

            vbool32_t m = __riscv_vmsgt_vx_i32m1_b32(diff, 3, vl);
            vint32m1_t term = __riscv_vsub_vv_i32m1(diff, diff, vl);
            term = __riscv_vadd_vv_i32m1_m(m, term, diff, vl);

            size_t cur_vl = vl;
            vint32m1_t acc = term;
            while (cur_vl > 1) {
                size_t half = (cur_vl + 1) >> 1;
                vint32m1_t other = __riscv_vslidedown_vx_i32m1(acc, (long)half, cur_vl);
                acc = __riscv_vadd_vv_i32m1(acc, other, cur_vl);
                cur_vl = half;
            }
            diff_sum += __riscv_vmv_x_s_i32m1_i32(acc);
            pos += (int)vl;
        }

        int local = (sum_even - sum_odd) + diff_sum;

        if (local < 0) {
            bucket_score[b] = -local;
            total += (-local) / 2;
        } else {
            bucket_score[b] = local;
            total += local;
        }
    }

    return total;
}
