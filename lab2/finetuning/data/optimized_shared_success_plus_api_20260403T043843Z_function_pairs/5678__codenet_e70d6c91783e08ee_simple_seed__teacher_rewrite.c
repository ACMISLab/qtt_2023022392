/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5678
 * Dataset record id: teacher::codenet_e70d6c91783e08ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_e70d6c91783e08ee_simple_seed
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
int update_day_costs(int a, int b, int *costs){
    int day = 0;
    int i;
    for(i = 1; i < a; ++i){
        int idx = i - 1;
        int v = costs[idx];
        v += (i % 3 == 0) ? 200 : 195;
        costs[idx] = v;
        day += v;
    }
    for(i = 1; i < b; ++i){
        int idx = (a - 1) + (i - 1);
        int v = costs[idx];
        v += (a % 3 != 0) ? 200 : 195;
        costs[idx] = v;
        day += v;
    }
    return day;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_day_costs(int a, int b, int *costs)
{
    int day = 0;

    int n1 = a - 1;
    if (n1 > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        int vl_i = (int)vlmax;

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        int off = 0;
        int vec_end = (vl_i > 0) ? ((n1 / vl_i) * vl_i) : 0;
        while (off < vec_end) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(costs + off), vlmax);
            v = __riscv_vadd_vx_i32m1(v, 195, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)(costs + off), v, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
            off += vl_i;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int32_t part = 0;
        __riscv_vse32_v_i32m1(&part, red, 1);
        day += (int)part;

        while (off < n1) {
            int v = costs[off] + 195;
            costs[off] = v;
            day += v;
            off++;
        }

        int extra = n1 / 3;
        if (extra > 0) {
            day += extra * 5;

            ptrdiff_t stride = (ptrdiff_t)(3 * (int)sizeof(int32_t));
            int k = 0;
            while (k < extra) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(extra - k));
                int32_t *base = (int32_t *)(costs + 2 + k * 3);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, stride, vl);
                v = __riscv_vadd_vx_i32m1(v, 5, vl);
                __riscv_vsse32_v_i32m1(base, stride, v, vl);
                k += (int)vl;
            }
        }
    }

    int n2 = b - 1;
    if (n2 > 0) {
        int inc2 = (a % 3 != 0) ? 200 : 195;
        int base = a - 1;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        int vl_i = (int)vlmax;
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        int off = 0;
        int vec_end = (vl_i > 0) ? ((n2 / vl_i) * vl_i) : 0;
        while (off < vec_end) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(costs + base + off), vlmax);
            v = __riscv_vadd_vx_i32m1(v, inc2, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)(costs + base + off), v, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
            off += vl_i;
        }

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        int32_t part = 0;
        __riscv_vse32_v_i32m1(&part, red, 1);
        day += (int)part;

        while (off < n2) {
            int v = costs[base + off] + inc2;
            costs[base + off] = v;
            day += v;
            off++;
        }
    }

    return day;
}
