/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6677
 * Dataset record id: teacher::codenet_1cf1a2e209d9269c_simple_seed::grounded_direct_v1
 * sample_id: codenet_1cf1a2e209d9269c_simple_seed
 * split: val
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
int get_simple(const int *g, int r, int c) {
    int ans = 0;
    for (int i = 0; i < c; ++i) {
        int t = 0;
        for (int j = 0; j < r; ++j) {
            t += g[j * c + i];
        }
        ans += (t > r - t) ? t : (r - t);
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_simple(const int *g, int r, int c)
{
    if (c <= 0 || r <= 0) {
        return 0;
    }

    const size_t cs = (size_t)c;
    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1(cs);
    vint32m1_t vans = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (; i + vlmax <= cs; i += vlmax) {
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        const int32_t *base = (const int32_t *)(g + i);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = base + (size_t)j * cs;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
        }

        vint32m1_t vrt = __riscv_vrsub_vx_i32m1(vsum, r, vlmax);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vrt, vlmax);
        vans = __riscv_vadd_vv_i32m1(vans, vmax, vlmax);
    }

    const size_t rem = cs - i;
    if (rem) {
        const size_t vl = __riscv_vsetvl_e32m1(rem);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        const int32_t *base = (const int32_t *)(g + i);

        for (int j = 0; j < r; ++j) {
            const int32_t *rowp = base + (size_t)j * cs;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vrt = __riscv_vrsub_vx_i32m1(vsum, r, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vrt, vl);
        vans = __riscv_vadd_vv_i32m1(vans, vmax, vl);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vans, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
