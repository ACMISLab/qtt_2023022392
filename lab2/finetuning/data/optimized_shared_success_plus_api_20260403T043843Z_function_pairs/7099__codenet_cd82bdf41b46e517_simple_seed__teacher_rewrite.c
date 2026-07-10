/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7099
 * Dataset record id: teacher::codenet_cd82bdf41b46e517_simple_seed::grounded_direct_v1
 * sample_id: codenet_cd82bdf41b46e517_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int cal(int bit, const int *feld, int *temp, int h, int w){
    int res = 0;
    for(int y = 1; y <= h; ++y){
        for(int x = 1; x <= w; ++x){
            int idx = y * (w + 1) + x;
            int v = feld[idx];
            temp[idx] = v;
            if(v == bit){
                ++res;
            }
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cal(int bit, const int *feld, int *temp, int h, int w)
{
    int res = 0;
    if (h <= 0 || w <= 0) {
        return 0;
    }

    int stride = w + 1;
    int32_t bit32 = (int32_t)bit;

    for (int y = 1; y <= h; ++y) {
        int base = y * stride + 1;
        const int32_t *src = (const int32_t *)(feld + base);
        int32_t *dst = (int32_t *)(temp + base);

        int x = 0;
        size_t vl = __riscv_vsetvl_e32m1((size_t)w);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vacc = vzero;

        for (; x + (int)vl <= w; x += (int)vl) {
            vint32m1_t v = __riscv_vle32_v_i32m1(src + x, vl);
            __riscv_vse32_v_i32m1(dst + x, v, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, bit32, vl);
            vint32m1_t vmatch = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmatch, vl);
        }

        vint32m1_t vrow_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
        int sum_buf[1];
        __riscv_vse32_v_i32m1(sum_buf, vrow_sum, 1);
        res += sum_buf[0];

        for (; x < w; ++x) {
            int32_t v = src[x];
            dst[x] = v;
            res += (v == bit32);
        }
    }

    return res;
}
