/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5433
 * Dataset record id: teacher::codenet_d81aa217403ba978_variant_a::grounded_direct_v1
 * sample_id: codenet_d81aa217403ba978_variant_a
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
int update_and_reduce_stride(int *data, int size, int pos, int stride, int threshold, int delta)
{
    if (data == 0 || size <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (pos < 0) pos = 0;
    if (pos > size) pos = size;

    int index = 0;
    int flag = 0;
    int *cpy = data;

    if (size + 2 > pos)
    {
        while (index < pos)
        {
            if (*cpy <= threshold)
            {
                flag++;
            }
            index++;
            cpy = cpy + 1;
        }

        if (flag == pos)
        {
            int j = pos;
            while (j < size)
            {
                if (data[j] < threshold)
                {
                    data[j] += delta;
                }
                else
                {
                    data[j] -= (delta / 2);
                }
                j += stride;
            }
        }
        else
        {
            int j = 1;
            while (j < size)
            {
                data[j] += (data[j - 1] > threshold) ? 1 : -1;
                j++;
            }
        }
    }

    int sum = 0;
    int k = 0;
    while (k < size)
    {
        if ((k % stride) == 0 && data[k] > 0)
        {
            sum += data[k];
        }
        k++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_and_reduce_stride(int *data, int size, int pos, int stride, int threshold, int delta)
{
    if (data == 0 || size <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (pos < 0) pos = 0;
    if (pos > size) pos = size;

    int flag = 0;

    if ((long long)size + 2 > (long long)pos)
    {
        if (pos > 0)
        {
            const int *p = data;
            int n = pos;

            size_t vlmax = __riscv_vsetvlmax_e32m1();
            vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            while (n > 0)
            {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, threshold, vl);
                vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                vcount = __riscv_vadd_vv_i32m1(vcount, inc, vl);
                p += (ptrdiff_t)vl;
                n -= (int)vl;
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
            flag = __riscv_vmv_x_s_i32m1_i32(red);
        }

        if (flag == pos)
        {
            int j = pos;
            int half = delta / 2;
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

            if (j < size)
            {
                int n = ((size - 1 - j) / stride) + 1;
                int *p = data + j;

                while (n > 0)
                {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                    vint32m1_t v = __riscv_vlse32_v_i32m1(p, byte_stride, vl);
                    vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, threshold, vl);
                    vint32m1_t v_add = __riscv_vadd_vx_i32m1(v, delta, vl);
                    vint32m1_t v_sub = __riscv_vsub_vx_i32m1(v, half, vl);
                    vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_sub, v_add, m_lt, vl);
                    __riscv_vsse32_v_i32m1(p, byte_stride, v_out, vl);
                    p += (ptrdiff_t)vl * (ptrdiff_t)stride;
                    n -= (int)vl;
                }
            }
        }
        else
        {
            int j = 1;
            while (j < size)
            {
                data[j] += (data[j - 1] > threshold) ? 1 : -1;
                j++;
            }
        }
    }

    int sum = 0;
    ptrdiff_t sum_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int n_sum = ((size - 1) / stride) + 1;
    int *p_sum = data;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (n_sum > 0)
    {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n_sum);
        vint32m1_t v = __riscv_vlse32_v_i32m1(p_sum, sum_byte_stride, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t v_pos = __riscv_vmerge_vvm_i32m1(vzero, v, m_pos, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v_pos, vl);
        p_sum += (ptrdiff_t)vl * (ptrdiff_t)stride;
        n_sum -= (int)vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    sum = __riscv_vmv_x_s_i32m1_i32(red);
    return sum;
}
