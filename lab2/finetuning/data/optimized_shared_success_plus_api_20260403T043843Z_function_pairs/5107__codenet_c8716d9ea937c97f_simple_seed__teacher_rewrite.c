/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5107
 * Dataset record id: teacher::codenet_c8716d9ea937c97f_simple_seed::grounded_direct_v1
 * sample_id: codenet_c8716d9ea937c97f_simple_seed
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
int column_majority_sum(const int *o, int r, int c) {
    int res = 0;
    for (int i = 0; i < c; i++) {
        int cnt = 0;
        for (int j = 0; j < r; j++) {
            if (o[j * c + i]) cnt++;
        }
        if (cnt <= r / 2) cnt = r - cnt;
        res += cnt;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(const int *o, int r, int c)
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)(const void *)o;
    const int half = r / 2;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
        vint32m1_t cntv = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = base + (ptrdiff_t)j * (ptrdiff_t)c + (ptrdiff_t)i;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            cntv = __riscv_vadd_vx_i32m1_m(m, cntv, 1, vl);
        }

        vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        vint32m1_t vrcnt = __riscv_vsub_vv_i32m1(vr, cntv, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(cntv, vrcnt, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vmaj, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
