/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6754
 * Dataset record id: teacher::codenet_3d6fd0b8dbc5598d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d6fd0b8dbc5598d_simple_seed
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
int count_change_coins(const int *price) {
    int cost = 1000 - price[0];
    int count = 0;
    while (cost >= 5) {
        if (cost >= 500) {
            cost -= 500;
        } else if (cost >= 100) {
            cost -= 100;
        } else if (cost >= 50) {
            cost -= 50;
        } else if (cost >= 10) {
            cost -= 10;
        } else {
            cost -= 5;
        }
        count++;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_change_coins(const int *price)
{
    int cost = 1000 - price[0];
    if (cost < 5) {
        return 0;
    }

    int q0 = cost / 500;
    cost -= q0 * 500;
    int q1 = cost / 100;
    cost -= q1 * 100;
    int q2 = cost / 50;
    cost -= q2 * 50;
    int q3 = cost / 10;
    cost -= q3 * 10;
    int q4 = cost / 5;

    int32_t qs[5] = {(int32_t)q0, (int32_t)q1, (int32_t)q2, (int32_t)q3, (int32_t)q4};

    const size_t vl = __riscv_vsetvl_e32m1(5);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    int i = 0;
    for (; i + (int)vl <= 5; i += (int)vl) {
        const vint32m1_t v = __riscv_vle32_v_i32m1(qs + i, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t r = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int sum = __riscv_vmv_x_s_i32m1_i32(r);

    for (; i < 5; ++i) {
        sum += (int)qs[i];
    }
    return sum;
}
