/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6996
 * Dataset record id: teacher::codenet_a2ecc36c588a2b31_simple_seed::grounded_direct_v1
 * sample_id: codenet_a2ecc36c588a2b31_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int range_sum_with_blocks_simple(const int *a, const int *block_sum, int start, int stop, int block_len) {
    int sum = 0;
    int i = start;
    while (i < stop && i % block_len != 0) {
        sum += a[i];
        i++;
    }
    while (i + block_len <= stop) {
        sum += block_sum[i / block_len];
        i += block_len;
    }
    while (i < stop) {
        sum += a[i];
        i++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int range_sum_with_blocks_simple(const int *a, const int *block_sum, int start, int stop, int block_len)
{
    int sum = 0;
    int i = start;

    while (i < stop && (i % block_len) != 0) {
        sum += a[i];
        i++;
    }

    if (i < stop) {
        int j0 = i / block_len;
        int j_end = stop / block_len;

        if (j0 < j_end) {
            int nblocks = j_end - j0;
            const int32_t *p = (const int32_t *)(block_sum + j0);

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)nblocks);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            while (nblocks > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)nblocks);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                p += vl;
                nblocks -= (int)vl;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            sum += (int)__riscv_vmv_x_s_i32m1_i32(red);

            i = j_end * block_len;
        }

        if (i < stop) {
            int n = stop - i;
            const int32_t *p = (const int32_t *)(a + i);

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            while (n > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                p += vl;
                n -= (int)vl;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            sum += (int)__riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    return sum;
}
