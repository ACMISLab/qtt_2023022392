/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2165
 * Dataset record id: teacher::codenet_4e78f70d997c9204_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e78f70d997c9204_simple_seed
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
int simple_seed_update(const int *src, int *dst, int m, int y, int d){
    int ret = 0;
    for(int i = 1; i < m; ++i){
        int v = src[i];
        int add = (y % 3 == 0 || i % 2 == 1) ? 20 : 19;
        v += add;
        dst[i] = v;
        ret += v;
    }
    ret += 195;
    ret += (d - 1);
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_update(const int *src, int *dst, int m, int y, int d)
{
    int ret = 0;

    if (m > 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(m - 1));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        if ((y % 3) == 0) {
            int i = 1;
            while (i < m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
                vint32m1_t vout = __riscv_vadd_vx_i32m1(vsrc, 20, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + i), vout, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
                i += (int)vl;
            }
        } else {
            int i = 1;
            while (i < m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((m - i + 1) / 2));
                vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(src + i), 8, vl);
                vint32m1_t vout = __riscv_vadd_vx_i32m1(vsrc, 20, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(dst + i), 8, vout, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
                i += (int)(vl * 2);
            }

            i = 2;
            while (i < m) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((m - i + 1) / 2));
                vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(src + i), 8, vl);
                vint32m1_t vout = __riscv_vadd_vx_i32m1(vsrc, 19, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(dst + i), 8, vout, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vout, vl);
                i += (int)(vl * 2);
            }
        }

        vlmax = __riscv_vsetvl_e32m1((size_t)(m - 1));
        vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vacc0, vlmax);
        int32_t sum_buf[1];
        __riscv_vse32_v_i32m1(sum_buf, vred, 1);
        ret += (int)sum_buf[0];
    }

    ret += 195;
    ret += (d - 1);
    return ret;
}
