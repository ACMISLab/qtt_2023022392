/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7292
 * Dataset record id: teacher::codenet_9ce1d0dcb72bdca4_simple_seed::grounded_direct_v1
 * sample_id: codenet_9ce1d0dcb72bdca4_simple_seed
 * split: test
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
void compute_day_batch(const int *y, const int *m, const int *d, int *out, int n) {
    for (int i = 0; i < n; ++i) {
        int years = y[i] - 1;
        int y3 = years / 3;
        int day = y3 * 200 + (years - y3) * 195;
        if (y[i] % 3 == 0) {
            day += (m[i] - 1) * 20 + d[i];
        }
        out[i] = day;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_day_batch(const int *y, const int *m, const int *d, int *out, int n)
{
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int32_t *yp = (const int32_t *)(y + i);
        const int32_t *mp = (const int32_t *)(m + i);
        const int32_t *dp = (const int32_t *)(d + i);
        int32_t *outp = (int32_t *)(out + i);

        vint32m1_t vy = __riscv_vle32_v_i32m1(yp, vl);
        vint32m1_t vyears = __riscv_vadd_vx_i32m1(vy, -1, vl);
        vint32m1_t vy3 = __riscv_vdiv_vx_i32m1(vyears, 3, vl);

        vint32m1_t vday = __riscv_vmul_vx_i32m1(vyears, 195, vl);
        vday = __riscv_vadd_vv_i32m1(vday, __riscv_vmul_vx_i32m1(vy3, 5, vl), vl);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vy, 3, vl);
        vbool32_t is_div3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);

        vint32m1_t vm = __riscv_vle32_v_i32m1(mp, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(dp, vl);
        vint32m1_t vadd = __riscv_vmul_vx_i32m1(__riscv_vadd_vx_i32m1(vm, -1, vl), 20, vl);
        vadd = __riscv_vadd_vv_i32m1(vadd, vd, vl);

        vday = __riscv_vadd_vv_i32m1_m(is_div3, vday, vadd, vl);
        __riscv_vse32_v_i32m1(outp, vday, vl);
        i += (int)vl;
    }
}
