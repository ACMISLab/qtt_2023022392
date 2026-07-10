/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5999
 * Dataset record id: teacher::codenet_23a6d6bb7e7d48fc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_23a6d6bb7e7d48fc_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int update_max_osenbei_count(const int *tate_counts, int C, int R, int max_num) {
    int osenbei_count = 0;
    for (int k = 0; k < C; k++) {
        int count_tmp = tate_counts[k];
        if (count_tmp * 2 < R) {
            osenbei_count += R - count_tmp;
        } else {
            osenbei_count += count_tmp;
        }
    }
    if (osenbei_count > max_num) {
        max_num = osenbei_count;
    }
    return max_num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_max_osenbei_count(const int *tate_counts, int C, int R, int max_num)
{
    int osenbei_count = 0;
    if (C > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)C);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        int k = 0;
        for (; k + (int)vl <= C; k += (int)vl) {
            vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(tate_counts + k), vl);
            vint32m1_t vrcnt = __riscv_vrsub_vx_i32m1(vcnt, (int32_t)R, vl);
            vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vrcnt, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmax, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int32_t sum_buf[1];
        __riscv_vse32_v_i32m1(sum_buf, vred, __riscv_vsetvl_e32m1(1));
        osenbei_count = (int)sum_buf[0];

        for (; k < C; ++k) {
            int count_tmp = tate_counts[k];
            int alt = R - count_tmp;
            osenbei_count += (count_tmp < alt) ? alt : count_tmp;
        }
    }

    if (osenbei_count > max_num) {
        max_num = osenbei_count;
    }
    return max_num;
}
