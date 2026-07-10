/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7192
 * Dataset record id: teacher::codenet_a9524cf2f3b50973_variant_a::whitelist_strict_v1
 * sample_id: codenet_a9524cf2f3b50973_variant_a
 * split: val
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
int locate_strided_prefix_target(const int *arr, int n, int stride, int target, int *final_sum)
{
    if (arr == 0 || n <= 0 || stride <= 0)
    {
        return -1;
    }

    int base = 0;
    int sum = 0;

    while (base < n)
    {
        int chunk = 0;
        int t = 0;

        while (t < stride && base + t < n)
        {
            int v = *(arr + base + t);
            if (v > 0)
            {
                chunk += v;
            }
            t++;
        }

        if (sum + chunk >= target)
        {
            break;
        }

        sum += chunk;
        base += stride;
    }

    if (base >= n)
    {
        return -1;
    }

    while (base < n)
    {
        int v = *(arr + base);
        if (v > 0)
        {
            sum += v;
        }

        if (sum >= target)
        {
            if (final_sum != 0)
            {
                *final_sum = sum;
            }
            return base;
        }

        base++;
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_strided_prefix_target(const int *arr, int n, int stride, int target, int *final_sum)
{
    if (arr == 0 || n <= 0 || stride <= 0)
    {
        return -1;
    }

    int base = 0;
    int sum = 0;

    while (base < n)
    {
        int remaining = n - base;
        int count = remaining < stride ? remaining : stride;
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vacc = vzero;

        for (int t = 0; t < count; t += (int)vl)
        {
            int rem = count - t;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(arr + base + t), vl);
            vbool32_t minvalid = __riscv_vmsgeu_vx_u32m1_b32(vid, (uint32_t)rem, vl);
            v = __riscv_vmerge_vxm_i32m1(v, 0, minvalid, vl);
            v = __riscv_vmax_vx_i32m1(v, 0, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vzero, vacc, vl);
        int chunk = __riscv_vmv_x_s_i32m1_i32(vred);

        if (sum + chunk >= target)
        {
            break;
        }

        sum += chunk;
        base += stride;
    }

    if (base >= n)
    {
        return -1;
    }

    while (base < n)
    {
        int v = *(arr + base);
        if (v > 0)
        {
            sum += v;
        }

        if (sum >= target)
        {
            if (final_sum != 0)
            {
                *final_sum = sum;
            }
            return base;
        }

        base++;
    }

    return -1;
}
