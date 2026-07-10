/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5218
 * Dataset record id: teacher::codenet_cea4cd714fd36292_variant_b::grounded_direct_v1
 * sample_id: codenet_cea4cd714fd36292_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long matrix_neighborhood_gcd_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            dst[i][j] = 0;
            j++;
        }
        i++;
    }

    if (rows < 2 || cols < 2) {
        return 0;
    }

    long long total = 0;
    i = 0;
    while (i < rows - 1) {
        int j = 0;
        while (j < cols - 1) {
            int a = src[i][j];
            int b = src[i][j + 1];
            int c = src[i + 1][j];
            int d = src[i + 1][j + 1];

            int gx = b - a;
            int gy = c - a;
            int gd = d - a;
            if (gx < 0) gx = -gx;
            if (gy < 0) gy = -gy;
            if (gd < 0) gd = -gd;

            int x = gx + gy;
            int y = gd;
            int g;

            if (x == 0) {
                g = y;
            } else if (y == 0) {
                g = x;
            } else {
                while (y > 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }

            dst[i][j] = g + ((a + b + c + d) & 1);
            total += dst[i][j];
            j++;
        }
        i++;
    }

    i = 0;
    while (i < rows - 1) {
        dst[i][cols - 1] = dst[i][cols - 2];
        i++;
    }

    int j = 0;
    while (j < cols) {
        dst[rows - 1][j] = dst[rows - 2][j];
        j++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_neighborhood_gcd_accumulate(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            __riscv_vse32_v_i32m1((int32_t *)&dst[i][j], __riscv_vmv_v_x_i32m1(0, vl), vl);
            j += (int)vl;
        }
    }

    if (rows < 2 || cols < 2) {
        return 0;
    }

    const int inner_cols = cols - 1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vsum = __riscv_vwadd_vv_i64m2(vzero, vzero, vlmax);

    for (int i = 0; i < rows - 1; ++i) {
        const int32_t *row0 = (const int32_t *)&src[i][0];
        const int32_t *row1 = (const int32_t *)&src[i + 1][0];

        for (int j = 0; j < inner_cols; j += (int)vlmax) {
            size_t remaining = (size_t)(inner_cols - j);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            vint32m1_t va = __riscv_vle32_v_i32m1_m(m, row0 + j, vlmax);
            vint32m1_t vb = __riscv_vle32_v_i32m1_m(m, row0 + j + 1, vlmax);
            vint32m1_t vc = __riscv_vle32_v_i32m1_m(m, row1 + j, vlmax);
            vint32m1_t vd = __riscv_vle32_v_i32m1_m(m, row1 + j + 1, vlmax);

            va = __riscv_vmerge_vvm_i32m1(va, vzero, m, vlmax);
            vb = __riscv_vmerge_vvm_i32m1(vb, vzero, m, vlmax);
            vc = __riscv_vmerge_vvm_i32m1(vc, vzero, m, vlmax);
            vd = __riscv_vmerge_vvm_i32m1(vd, vzero, m, vlmax);

            vint32m1_t vpar = __riscv_vand_vx_i32m1(
                __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(va, vb, vlmax),
                                      __riscv_vadd_vv_i32m1(vc, vd, vlmax),
                                      vlmax),
                1, vlmax);

            vint32m1_t gx = __riscv_vsub_vv_i32m1(vb, va, vlmax);
            vint32m1_t gy = __riscv_vsub_vv_i32m1(vc, va, vlmax);
            vint32m1_t gd = __riscv_vsub_vv_i32m1(vd, va, vlmax);

            vbool32_t mx = __riscv_vmslt_vx_i32m1_b32(gx, 0, vlmax);
            vbool32_t my = __riscv_vmslt_vx_i32m1_b32(gy, 0, vlmax);
            vbool32_t md = __riscv_vmslt_vx_i32m1_b32(gd, 0, vlmax);

            gx = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(gx, vlmax), gx, mx, vlmax);
            gy = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(gy, vlmax), gy, my, vlmax);
            gd = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(gd, vlmax), gd, md, vlmax);

            vint32m1_t x = __riscv_vadd_vv_i32m1(gx, gy, vlmax);
            vint32m1_t y = gd;

            for (;;) {
                vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(y, 0, vlmax);
                if (__riscv_vfirst_m_b32(mnz, vlmax) < 0) {
                    break;
                }
                vint32m1_t r = __riscv_vrem_vv_i32m1_m(mnz, x, y, vlmax);
                x = __riscv_vmerge_vvm_i32m1(y, x, mnz, vlmax);
                y = __riscv_vmerge_vvm_i32m1(r, y, mnz, vlmax);
            }

            vint32m1_t vout = __riscv_vadd_vv_i32m1(x, vpar, vlmax);
            __riscv_vse32_v_i32m1_m(m, (int32_t *)&dst[i][j], vout, vlmax);

            vsum = __riscv_vwadd_wv_i64m2(vsum, vout, vlmax);
        }
    }

    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vinit64 = __riscv_vmv_v_x_i64m1(0, vl64);
    vint64m1_t vred64 = __riscv_vredsum_vs_i64m2_i64m1(vsum, vinit64, vl64);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vred64);

    for (int i = 0; i < rows - 1; ++i) {
        dst[i][cols - 1] = dst[i][cols - 2];
    }

    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
        vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&dst[rows - 2][j], vl);
        __riscv_vse32_v_i32m1((int32_t *)&dst[rows - 1][j], vrow, vl);
        j += (int)vl;
    }

    return total;
}
