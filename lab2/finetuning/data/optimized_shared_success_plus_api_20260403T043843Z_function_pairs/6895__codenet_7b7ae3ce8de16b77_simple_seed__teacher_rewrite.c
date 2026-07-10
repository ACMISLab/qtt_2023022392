/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6895
 * Dataset record id: teacher::codenet_7b7ae3ce8de16b77_simple_seed::grounded_direct_v1
 * sample_id: codenet_7b7ae3ce8de16b77_simple_seed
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
void setpolloc(int *list, int *dp1, int *dp2, int limit) {
    int i;
    for (i = 1; i * (i + 1) * (i + 2) / 6 <= limit; ++i) {
        int v = i * (i + 1) * (i + 2) / 6;
        list[i] = v;
        dp1[v] = 1;
        dp2[v] = v & 1;
    }
    list[i] = i * (i + 1) * (i + 2) / 6;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void setpolloc(int *list, int *dp1, int *dp2, int limit)
{
    int i = 1;
    int i_max = 0;
    int64_t t = 1;
    int64_t d1 = 3;
    int64_t d2 = 3;

    while (t <= (int64_t)limit) {
        i_max = i;
        t += d1;
        d1 += d2;
        d2 += 1;
        i++;
    }

    if (i_max <= 0) {
        list[1] = 1;
        return;
    }

    int remaining = i_max;
    int idx = 1;

    size_t vl_init = __riscv_vsetvl_e32m1((size_t)remaining);
    int32_t tbuf[vl_init];
    int32_t d1buf[vl_init];
    int32_t d2buf[vl_init];

    int64_t tt = 1;
    int64_t dd1 = 3;
    int64_t dd2 = 3;
    for (size_t k = 0; k < vl_init; k++) {
        tbuf[k] = (int32_t)tt;
        d1buf[k] = (int32_t)dd1;
        d2buf[k] = (int32_t)dd2;
        tt += dd1;
        dd1 += dd2;
        dd2 += 1;
    }

    vint32m1_t vt = __riscv_vle32_v_i32m1((const int32_t *)tbuf, vl_init);
    vint32m1_t vd1 = __riscv_vle32_v_i32m1((const int32_t *)d1buf, vl_init);
    vint32m1_t vd2 = __riscv_vle32_v_i32m1((const int32_t *)d2buf, vl_init);

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        __riscv_vse32_v_i32m1((int32_t *)(list + idx), vt, vl);

        {
            vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vt);
            vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vpar = __riscv_vand_vx_i32m1(vt, 1, vl);
            __riscv_vsuxei32_v_i32m1((int32_t *)dp1, voff, vone, vl);
            __riscv_vsuxei32_v_i32m1((int32_t *)dp2, voff, vpar, vl);
        }

        idx += (int)vl;
        remaining -= (int)vl;
        if (remaining <= 0) {
            break;
        }

        int32_t n = (int32_t)vl;
        int64_t c2_64 = ((int64_t)n * (int64_t)(n - 1)) / 2;
        int64_t c3_64 = ((int64_t)n * (int64_t)(n - 1) * (int64_t)(n - 2)) / 6;
        int32_t c2 = (int32_t)c2_64;
        int32_t c3 = (int32_t)c3_64;

        vint32m1_t t_new = __riscv_vadd_vv_i32m1(vt, __riscv_vmul_vx_i32m1(vd1, n, vl), vl);
        t_new = __riscv_vadd_vv_i32m1(t_new, __riscv_vmul_vx_i32m1(vd2, c2, vl), vl);
        t_new = __riscv_vadd_vx_i32m1(t_new, c3, vl);

        vint32m1_t d1_new = __riscv_vadd_vv_i32m1(vd1, __riscv_vmul_vx_i32m1(vd2, n, vl), vl);
        d1_new = __riscv_vadd_vx_i32m1(d1_new, c2, vl);

        vint32m1_t d2_new = __riscv_vadd_vx_i32m1(vd2, n, vl);

        vt = t_new;
        vd1 = d1_new;
        vd2 = d2_new;
    }

    list[i_max + 1] = (int)t;
}
