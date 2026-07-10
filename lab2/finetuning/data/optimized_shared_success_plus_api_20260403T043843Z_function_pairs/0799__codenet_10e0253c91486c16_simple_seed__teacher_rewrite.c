/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0799
 * Dataset record id: teacher::codenet_10e0253c91486c16_simple_seed::grounded_direct_v1
 * sample_id: codenet_10e0253c91486c16_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int max_min_diff_simple(int *restrict hole, int l) {
    int max = 0;
    int min = 0;
    int high_pow = 1;
    for (int i = 1; i < l; ++i) {
        high_pow *= 10;
    }
    int low_pow = 1;
    int l2 = l;
    while (l2 > 0) {
        int m = 0;
        int found = 0;
        for (int i = 9; i >= 0; --i) {
            int available = hole[i] > 0;
            int take = available && !found;
            hole[i] -= take;
            m = take ? i : m;
            found |= available;
        }
        max += m * high_pow;
        min += m * low_pow;
        high_pow /= 10;
        low_pow *= 10;
        --l2;
    }
    return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_min_diff_simple(int *restrict hole, int l)
{
    if (l <= 0) {
        return 0;
    }

    int high_pow = 1;
    for (int i = 1; i < l; ++i) {
        high_pow *= 10;
    }
    int low_pow = 1;

    int cnt[10];
    int remaining = l;
    for (int d = 9; d >= 0; --d) {
        int avail = hole[d];
        if (avail < 0) {
            avail = 0;
        }
        int use = avail < remaining ? avail : remaining;
        cnt[d] = use;
        hole[d] -= use;
        remaining -= use;
    }
    if (remaining > 0) {
        cnt[0] += remaining;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(l < 64 ? l : 64));
    vint32m1_t vacc_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_min = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int d = 9; d >= 0; --d) {
        int n = cnt[d];
        while (n > 0) {
            size_t avl = (size_t)(n < 64 ? n : 64);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            int32_t high_buf[64];
            int32_t low_buf[64];

            int hp = high_pow;
            int lp = low_pow;
            for (size_t j = 0; j < vl; ++j) {
                high_buf[j] = (int32_t)hp;
                low_buf[j] = (int32_t)lp;
                hp /= 10;
                lp *= 10;
            }
            high_pow = hp;
            low_pow = lp;

            vint32m1_t vhigh = __riscv_vle32_v_i32m1(high_buf, vl);
            vint32m1_t vlow = __riscv_vle32_v_i32m1(low_buf, vl);

            vint32m1_t vhscaled = __riscv_vmul_vx_i32m1(vhigh, (int32_t)d, vl);
            vint32m1_t vlscaled = __riscv_vmul_vx_i32m1(vlow, (int32_t)d, vl);

            vacc_max = __riscv_vadd_vv_i32m1(vacc_max, vhscaled, vl);
            vacc_min = __riscv_vadd_vv_i32m1(vacc_min, vlscaled, vl);

            n -= (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmaxsum = __riscv_vredsum_vs_i32m1_i32m1(vacc_max, vzero, vlmax);
    int32_t max_sum = 0;
    __riscv_vse32_v_i32m1(&max_sum, vmaxsum, (size_t)1);

    vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vminsum = __riscv_vredsum_vs_i32m1_i32m1(vacc_min, vzero, vlmax);
    int32_t min_sum = 0;
    __riscv_vse32_v_i32m1(&min_sum, vminsum, (size_t)1);

    int max = (int)max_sum;
    int min = (int)min_sum;
    return max - min;
}
