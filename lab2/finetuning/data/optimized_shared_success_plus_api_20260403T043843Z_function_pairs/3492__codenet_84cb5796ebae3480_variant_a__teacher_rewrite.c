/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3492
 * Dataset record id: teacher::codenet_84cb5796ebae3480_variant_a::grounded_direct_v1
 * sample_id: codenet_84cb5796ebae3480_variant_a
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
int find_bounded_stride_run(const int *data, int n, int run_len, int stride, int low, int high, long long *run_sum)
{
    if (data == 0 || run_sum == 0 || n <= 0 || run_len <= 0 || stride <= 0)
        return -1;

    if (low > high)
    {
        int t = low;
        low = high;
        high = t;
    }

    int i = 0;
    while (i + (run_len - 1) * stride < n)
    {
        int j = 0;
        long long sum = 0;

        while (j < run_len)
        {
            int v = data[i + j * stride];
            if (v < low || v > high)
                break;

            sum += (long long)v;
            j++;
        }

        if (j == run_len)
        {
            *run_sum = sum;
            return i;
        }
        else if (j > 0)
        {
            i += j;
        }
        else
        {
            i += 1;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_bounded_stride_run(const int *data, int n, int run_len, int stride, int low, int high, long long *run_sum)
{
    if (data == 0 || run_sum == 0 || n <= 0 || run_len <= 0 || stride <= 0)
        return -1;

    if (low > high)
    {
        int t = low;
        low = high;
        high = t;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax32 = __riscv_vsetvlmax_e32m1();
    size_t vlmax64 = __riscv_vsetvlmax_e64m2();
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax32);
    int i = 0;

    while (i + (run_len - 1) * stride < n)
    {
        int j = 0;
        long long sum_tail = 0;
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax64);

        if ((size_t)run_len <= vlmax32) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)run_len);
            const int32_t *base = (const int32_t *)(data + i);
            vint32m1_t vals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vals, low, vl);
            vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vals, high, vl);
            vbool32_t fail = __riscv_vmor_mm_b32(lt, gt, vl);

            long first_fail = __riscv_vfirst_m_b32(fail, vl);
            size_t adv = (first_fail < 0) ? vl : (size_t)first_fail;

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m_prefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)adv, vl);
            vint32m1_t vals_prefix = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vals, m_prefix, vl);
            vint64m2_t vals64 = __riscv_vwcvt_x_x_v_i64m2(vals_prefix, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vals64, vl);

            j = (int)adv;
        } else {
            while (j + (int)vlmax32 <= run_len) {
                size_t vl = vlmax32;
                const int32_t *base = (const int32_t *)(data + i + j * stride);
                vint32m1_t vals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vals, low, vl);
                vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vals, high, vl);
                vbool32_t fail = __riscv_vmor_mm_b32(lt, gt, vl);

                long first_fail = __riscv_vfirst_m_b32(fail, vl);
                size_t adv = (first_fail < 0) ? vl : (size_t)first_fail;

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t m_prefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)adv, vl);
                vint32m1_t vals_prefix = __riscv_vmerge_vvm_i32m1(vzero32, vals, m_prefix, vl);
                vint64m2_t vals64 = __riscv_vwcvt_x_x_v_i64m2(vals_prefix, vl);
                vsum = __riscv_vadd_vv_i64m2(vsum, vals64, vl);

                j += (int)adv;
                if (adv < vl) {
                    break;
                }
            }

            if (j > 0 && j < run_len) {
                int rem = run_len - j;
                int advanced = 0;
                for (int t = 0; t < rem; ++t) {
                    int v = data[i + (j + t) * stride];
                    if (v < low || v > high) {
                        break;
                    }
                    sum_tail += (long long)v;
                    advanced++;
                }
                j += advanced;
            }
        }

        if (j == run_len)
        {
            vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero1, vlmax32);
            long long sum_vec = __riscv_vmv_x_s_i64m1_i64(vsum_red);
            *run_sum = sum_vec + sum_tail;
            return i;
        }
        else if (j > 0)
        {
            i += j;
        }
        else
        {
            i += 1;
        }
    }

    return -1;
}
