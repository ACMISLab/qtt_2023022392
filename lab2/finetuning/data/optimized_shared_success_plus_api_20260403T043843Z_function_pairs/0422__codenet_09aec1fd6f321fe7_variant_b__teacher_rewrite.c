/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0422
 * Dataset record id: teacher::codenet_09aec1fd6f321fe7_variant_b::grounded_direct_v1
 * sample_id: codenet_09aec1fd6f321fe7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void matrix_cross_gcd_accumulate(const int *src, long long *dst, int rows, int cols, int stride) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int idx = i * stride + j;

            if (i == 0 || j == 0 || i == rows - 1 || j == cols - 1) {
                dst[idx] = 0;
                j++;
                continue;
            }

            long long center = (long long)src[idx];
            if (center < 0) {
                center = -center;
            }

            long long neighbors[4];
            neighbors[0] = (long long)src[(i - 1) * stride + j];
            neighbors[1] = (long long)src[(i + 1) * stride + j];
            neighbors[2] = (long long)src[i * stride + (j - 1)];
            neighbors[3] = (long long)src[i * stride + (j + 1)];

            long long acc = 0;
            int k = 0;
            while (k < 4) {
                long long a = center;
                long long b = neighbors[k];
                if (b < 0) {
                    b = -b;
                }

                if (a == 0) {
                    acc += b;
                    k++;
                    continue;
                }
                if (b == 0) {
                    acc += a;
                    k++;
                    continue;
                }

                while (b != 0) {
                    long long t = a % b;
                    a = b;
                    b = t;
                }

                acc += a;
                k++;
            }

            dst[idx] = acc;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_cross_gcd_accumulate(const int *src, long long *dst, int rows, int cols, int stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    for (int j = 0; j < cols; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(dst + j), vzero, vl);
        j += (int)vl;
    }

    if (rows > 1) {
        long long *bottom = dst + (ptrdiff_t)(rows - 1) * (ptrdiff_t)stride;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(bottom + j), vzero, vl);
            j += (int)vl;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        dst[(ptrdiff_t)i * (ptrdiff_t)stride] = 0;
        if (cols > 1) {
            dst[(ptrdiff_t)i * (ptrdiff_t)stride + (cols - 1)] = 0;
        }

        if (cols <= 2) {
            continue;
        }

        int j = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int32_t *pc = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride + j);
            const int32_t *pn = (const int32_t *)(src + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride + j);
            const int32_t *ps = (const int32_t *)(src + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride + j);
            const int32_t *pw = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride + (j - 1));
            const int32_t *pe = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride + (j + 1));

            vint32m1_t vc32 = __riscv_vle32_v_i32m1(pc, vl);
            vint32m1_t vn32 = __riscv_vle32_v_i32m1(pn, vl);
            vint32m1_t vs32 = __riscv_vle32_v_i32m1(ps, vl);
            vint32m1_t vw32 = __riscv_vle32_v_i32m1(pw, vl);
            vint32m1_t ve32 = __riscv_vle32_v_i32m1(pe, vl);

            vint64m2_t vc = __riscv_vwadd_vx_i64m2(vc32, 0, vl);
            vint64m2_t vn = __riscv_vwadd_vx_i64m2(vn32, 0, vl);
            vint64m2_t vs = __riscv_vwadd_vx_i64m2(vs32, 0, vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(vw32, 0, vl);
            vint64m2_t ve = __riscv_vwadd_vx_i64m2(ve32, 0, vl);

            vint64m2_t sign = __riscv_vsra_vx_i64m2(vc, 63, vl);
            vc = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vc, sign, vl), sign, vl);

            sign = __riscv_vsra_vx_i64m2(vn, 63, vl);
            vn = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vn, sign, vl), sign, vl);

            sign = __riscv_vsra_vx_i64m2(vs, 63, vl);
            vs = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vs, sign, vl), sign, vl);

            sign = __riscv_vsra_vx_i64m2(vw, 63, vl);
            vw = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(vw, sign, vl), sign, vl);

            sign = __riscv_vsra_vx_i64m2(ve, 63, vl);
            ve = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(ve, sign, vl), sign, vl);

            vint64m2_t g_n = vc;
            vint64m2_t b_n = vn;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i64m2_b32(b_n, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vbool32_t mz = __riscv_vmseq_vx_i64m2_b32(b_n, 0, vl);
                vint64m2_t b_safe = __riscv_vadd_vx_i64m2_m(mz, b_n, 1, vl);
                vint64m2_t t = __riscv_vrem_vv_i64m2(g_n, b_safe, vl);
                vint64m2_t da = __riscv_vsub_vv_i64m2(b_n, g_n, vl);
                g_n = __riscv_vadd_vv_i64m2_m(m, g_n, da, vl);
                vint64m2_t db = __riscv_vsub_vv_i64m2(t, b_n, vl);
                b_n = __riscv_vadd_vv_i64m2_m(m, b_n, db, vl);
            }

            vint64m2_t g_s = vc;
            vint64m2_t b_s = vs;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i64m2_b32(b_s, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vbool32_t mz = __riscv_vmseq_vx_i64m2_b32(b_s, 0, vl);
                vint64m2_t b_safe = __riscv_vadd_vx_i64m2_m(mz, b_s, 1, vl);
                vint64m2_t t = __riscv_vrem_vv_i64m2(g_s, b_safe, vl);
                vint64m2_t da = __riscv_vsub_vv_i64m2(b_s, g_s, vl);
                g_s = __riscv_vadd_vv_i64m2_m(m, g_s, da, vl);
                vint64m2_t db = __riscv_vsub_vv_i64m2(t, b_s, vl);
                b_s = __riscv_vadd_vv_i64m2_m(m, b_s, db, vl);
            }

            vint64m2_t g_w = vc;
            vint64m2_t b_w = vw;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i64m2_b32(b_w, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vbool32_t mz = __riscv_vmseq_vx_i64m2_b32(b_w, 0, vl);
                vint64m2_t b_safe = __riscv_vadd_vx_i64m2_m(mz, b_w, 1, vl);
                vint64m2_t t = __riscv_vrem_vv_i64m2(g_w, b_safe, vl);
                vint64m2_t da = __riscv_vsub_vv_i64m2(b_w, g_w, vl);
                g_w = __riscv_vadd_vv_i64m2_m(m, g_w, da, vl);
                vint64m2_t db = __riscv_vsub_vv_i64m2(t, b_w, vl);
                b_w = __riscv_vadd_vv_i64m2_m(m, b_w, db, vl);
            }

            vint64m2_t g_e = vc;
            vint64m2_t b_e = ve;
            while (1) {
                vbool32_t m = __riscv_vmsne_vx_i64m2_b32(b_e, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vbool32_t mz = __riscv_vmseq_vx_i64m2_b32(b_e, 0, vl);
                vint64m2_t b_safe = __riscv_vadd_vx_i64m2_m(mz, b_e, 1, vl);
                vint64m2_t t = __riscv_vrem_vv_i64m2(g_e, b_safe, vl);
                vint64m2_t da = __riscv_vsub_vv_i64m2(b_e, g_e, vl);
                g_e = __riscv_vadd_vv_i64m2_m(m, g_e, da, vl);
                vint64m2_t db = __riscv_vsub_vv_i64m2(t, b_e, vl);
                b_e = __riscv_vadd_vv_i64m2_m(m, b_e, db, vl);
            }

            vint64m2_t acc0 = __riscv_vadd_vv_i64m2(g_n, g_s, vl);
            vint64m2_t acc1 = __riscv_vadd_vv_i64m2(g_w, g_e, vl);
            vint64m2_t acc = __riscv_vadd_vv_i64m2(acc0, acc1, vl);

            __riscv_vse64_v_i64m2((int64_t *)(dst + (ptrdiff_t)i * (ptrdiff_t)stride + j), acc, vl);

            j += (int)vl;
            remaining -= (int)vl;
        }
    }
}
