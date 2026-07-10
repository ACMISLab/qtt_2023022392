/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3746
 * Dataset record id: teacher::codenet_9015f43781bada98_simple_seed::grounded_direct_v1
 * sample_id: codenet_9015f43781bada98_simple_seed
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
int apply_cnt_mask(int n, const int *cnt, int num, const int *c, int *puz) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        int ci = cnt[i];
        int active = ci >= 3;
        int base = i * 5;
        res += active * ci * num;
        puz[base + 0] = (active && c[0]) ? -1 : puz[base + 0];
        puz[base + 1] = (active && c[1]) ? -1 : puz[base + 1];
        puz[base + 2] = (active && c[2]) ? -1 : puz[base + 2];
        puz[base + 3] = (active && c[3]) ? -1 : puz[base + 3];
        puz[base + 4] = (active && c[4]) ? -1 : puz[base + 4];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int apply_cnt_mask(int n, const int *cnt, int num, const int *c, int *puz)
{
    if (n <= 0) {
        return 0;
    }

    const int c0 = (c[0] != 0);
    const int c1 = (c[1] != 0);
    const int c2 = (c[2] != 0);
    const int c3 = (c[3] != 0);
    const int c4 = (c[4] != 0);

    const ptrdiff_t stride_bytes = (ptrdiff_t)(5 * (int)sizeof(int));

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)(cnt + i), vl);
        vbool32_t mactive = __riscv_vmsge_vx_i32m1_b32(vcnt, 3, vl);

        vint32m1_t vprod = __riscv_vmul_vx_i32m1(vcnt, (int32_t)num, vl);
        vacc = __riscv_vadd_vv_i32m1_m(mactive, vacc, vprod, vl);

        int32_t *pbase = (int32_t *)(puz + i * 5);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);

        if (c0) {
            __riscv_vsse32_v_i32m1_m(mactive, (int32_t *)(pbase + 0), stride_bytes, vneg1, vl);
        }
        if (c1) {
            __riscv_vsse32_v_i32m1_m(mactive, (int32_t *)(pbase + 1), stride_bytes, vneg1, vl);
        }
        if (c2) {
            __riscv_vsse32_v_i32m1_m(mactive, (int32_t *)(pbase + 2), stride_bytes, vneg1, vl);
        }
        if (c3) {
            __riscv_vsse32_v_i32m1_m(mactive, (int32_t *)(pbase + 3), stride_bytes, vneg1, vl);
        }
        if (c4) {
            __riscv_vsse32_v_i32m1_m(mactive, (int32_t *)(pbase + 4), stride_bytes, vneg1, vl);
        }

        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
