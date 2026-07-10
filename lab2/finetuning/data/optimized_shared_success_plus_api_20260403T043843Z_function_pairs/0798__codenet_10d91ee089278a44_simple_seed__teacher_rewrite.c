/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0798
 * Dataset record id: teacher::codenet_10d91ee089278a44_simple_seed::grounded_direct_v1
 * sample_id: codenet_10d91ee089278a44_simple_seed
 * split: train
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
int accumulate_and_zero_runs(int *row, int n) {
    int ret = 0;
    int i = 0;
    int run_len = 0;
    int prev = 0;
    while (i < n) {
        int v = row[i];
        if (i == 0 || v != prev) {
            run_len = 1;
        } else {
            run_len++;
        }
        if (run_len == 3) {
            ret += v * 3;
            row[i] = 0;
            row[i - 1] = 0;
            row[i - 2] = 0;
        } else if (run_len > 3) {
            ret += v;
            row[i] = 0;
        }
        prev = v;
        i++;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_and_zero_runs(int *row, int n)
{
    if (n <= 0) return 0;

    int total;
    {
        const int32_t *p = (const int32_t *)row;
        size_t nsz = (size_t)n;

        size_t vlmax = __riscv_vsetvl_e32m1(nsz);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t i = 0;
        while (i < nsz) {
            size_t vl = __riscv_vsetvl_e32m1(nsz - i);
            vint32m1_t v = __riscv_vle32_v_i32m1(p + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            i += vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vsum, (size_t)1);
        total = (int)tmp;
    }

    int short_sum = 0;
    {
        int i = 0;
        while (i < n) {
            int v = row[i];
            int j = i + 1;
            while (j < n && row[j] == v) j++;
            int len = j - i;

            if (len < 3) {
                short_sum += v * len;
            } else {
                int32_t *p = (int32_t *)row + i;
                int off = 0;
                while (off < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1(p + off, vzero, vl);
                    off += (int)vl;
                }
            }

            i = j;
        }
    }

    return total - short_sum;
}
