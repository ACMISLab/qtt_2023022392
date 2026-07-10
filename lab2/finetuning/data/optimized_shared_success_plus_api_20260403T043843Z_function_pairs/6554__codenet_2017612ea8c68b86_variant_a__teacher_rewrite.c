/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6554
 * Dataset record id: teacher::codenet_2017612ea8c68b86_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_2017612ea8c68b86_variant_a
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
int find_best_stride_match(const int *data, int data_len, const int *pattern, int pattern_len, int stride, int tolerance)
{
    if (data == 0 || pattern == 0 || data_len <= 0 || pattern_len <= 0 || stride <= 0 || tolerance < 0)
        return -1;

    if ((pattern_len - 1) * stride >= data_len)
        return -1;

    int best_pos = -1;
    long long best_score = -1;

    for (int pos = 0; pos + (pattern_len - 1) * stride < data_len; ++pos)
    {
        long long score = 0;
        int miss_count = 0;

        for (int j = 0; j < pattern_len; ++j)
        {
            int idx = pos + j * stride;
            int diff = data[idx] - pattern[j];
            if (diff < 0)
                diff = -diff;

            if (diff > tolerance)
            {
                ++miss_count;
                score -= diff;
                if (miss_count > pattern_len / 4)
                    break;
            }
            else
            {
                score += (tolerance - diff + 1);
            }
        }

        if (miss_count <= pattern_len / 4 && score > best_score)
        {
            best_score = score;
            best_pos = pos;
        }
    }

    return best_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_best_stride_match(const int *data, int data_len, const int *pattern, int pattern_len, int stride, int tolerance)
{
    if (data == 0 || pattern == 0 || data_len <= 0 || pattern_len <= 0 || stride <= 0 || tolerance < 0)
        return -1;

    if ((pattern_len - 1) * stride >= data_len)
        return -1;

    int best_pos = -1;
    long long best_score = -1;
    int miss_limit = pattern_len / 4;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int pos = 0; pos + (pattern_len - 1) * stride < data_len; ++pos)
    {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m1_t vzero64_r = __riscv_vmv_v_x_i64m1(0, vlmax);

        vint32m1_t vmiss_acc = vzero32;
        vint64m2_t vscore_acc = vzero64;

        for (int j = 0; j < pattern_len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pattern_len - j));
            const int *pdata = data + pos + j * stride;
            vint32m1_t vdata = __riscv_vlse32_v_i32m1((const int32_t *)pdata, byte_stride, vl);
            vint32m1_t vpat = __riscv_vle32_v_i32m1((const int32_t *)(pattern + j), vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vdata, vpat, vl);
            vint32m1_t vsign = __riscv_vsra_vx_i32m1(vdiff, 31, vl);
            vint32m1_t vtmp = __riscv_vxor_vv_i32m1(vdiff, vsign, vl);
            vint32m1_t vabs = __riscv_vsub_vv_i32m1(vtmp, vsign, vl);

            vbool32_t mmiss = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vl);
            vbool32_t mgood = __riscv_vmsle_vx_i32m1_b32(vabs, tolerance, vl);

            vmiss_acc = __riscv_vadd_vx_i32m1_m(mmiss, vmiss_acc, 1, vl);

            vint64m2_t vabs_w = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
            vscore_acc = __riscv_vsub_vv_i64m2_m(mmiss, vscore_acc, vabs_w, vl);

            vint32m1_t vt = __riscv_vmv_v_x_i32m1(tolerance, vl);
            vint32m1_t vpos = __riscv_vsub_vv_i32m1(vt, vabs, vl);
            vpos = __riscv_vadd_vx_i32m1(vpos, 1, vl);
            vint64m2_t vpos_w = __riscv_vwadd_vx_i64m2(vpos, 0, vl);
            vscore_acc = __riscv_vadd_vv_i64m2_m(mgood, vscore_acc, vpos_w, vl);

            j += (int)vl;
        }

        vint32m1_t vmiss_sum = __riscv_vredsum_vs_i32m1_i32m1(vmiss_acc, vzero32, vlmax);
        int miss_count = __riscv_vmv_x_s_i32m1_i32(vmiss_sum);

        vint64m1_t vscore_sum = __riscv_vredsum_vs_i64m2_i64m1(vscore_acc, vzero64_r, vlmax);
        long long score = __riscv_vmv_x_s_i64m1_i64(vscore_sum);

        if (miss_count <= miss_limit && score > best_score)
        {
            best_score = score;
            best_pos = pos;
        }
    }

    return best_pos;
}
