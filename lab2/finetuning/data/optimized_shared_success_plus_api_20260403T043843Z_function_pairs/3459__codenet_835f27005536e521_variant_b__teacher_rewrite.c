/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3459
 * Dataset record id: teacher::codenet_835f27005536e521_variant_b::grounded_direct_v1
 * sample_id: codenet_835f27005536e521_variant_b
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
int fenwick2d_rect_query(const int *tree, int rows, int cols, int top, int left, int bottom, int right) {
    if (tree == 0 || rows <= 1 || cols <= 1) return 0;

    if (top < 1) top = 1;
    if (left < 1) left = 1;
    if (bottom > rows - 1) bottom = rows - 1;
    if (right > cols - 1) right = cols - 1;
    if (top > bottom || left > right) return 0;

    int s_br = 0, s_tr = 0, s_bl = 0, s_tl = 0;
    int i, j;

    i = bottom;
    while (i > 0) {
        j = right;
        while (j > 0) {
            s_br += tree[i * cols + j];
            j -= j & -j;
        }
        i -= i & -i;
    }

    i = top - 1;
    while (i > 0) {
        j = right;
        while (j > 0) {
            s_tr += tree[i * cols + j];
            j -= j & -j;
        }
        i -= i & -i;
    }

    i = bottom;
    while (i > 0) {
        j = left - 1;
        while (j > 0) {
            s_bl += tree[i * cols + j];
            j -= j & -j;
        }
        i -= i & -i;
    }

    i = top - 1;
    while (i > 0) {
        j = left - 1;
        while (j > 0) {
            s_tl += tree[i * cols + j];
            j -= j & -j;
        }
        i -= i & -i;
    }

    return s_br - s_tr - s_bl + s_tl;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fenwick2d_rect_query(const int *tree, int rows, int cols, int top, int left, int bottom,
                         int right)
{
    if (tree == 0 || rows <= 1 || cols <= 1) return 0;

    if (top < 1) top = 1;
    if (left < 1) left = 1;
    if (bottom > rows - 1) bottom = rows - 1;
    if (right > cols - 1) right = cols - 1;
    if (top > bottom || left > right) return 0;

    int buf[1024];
    int s_br = 0, s_tr = 0, s_bl = 0, s_tl = 0;

    /* bottom-right */
    {
        int cnt = 0;
        for (int i = bottom; i > 0; i -= i & -i) {
            for (int j = right; j > 0; j -= j & -j) {
                buf[cnt++] = tree[i * cols + j];
            }
        }

        if (cnt) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int p = 0; p < cnt; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - p));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(buf + p), vl);
                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
                p += (int)vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            s_br = __riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    /* top-right */
    {
        int cnt = 0;
        for (int i = top - 1; i > 0; i -= i & -i) {
            for (int j = right; j > 0; j -= j & -j) {
                buf[cnt++] = tree[i * cols + j];
            }
        }

        if (cnt) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int p = 0; p < cnt; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - p));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(buf + p), vl);
                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
                p += (int)vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            s_tr = __riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    /* bottom-left */
    {
        int cnt = 0;
        for (int i = bottom; i > 0; i -= i & -i) {
            for (int j = left - 1; j > 0; j -= j & -j) {
                buf[cnt++] = tree[i * cols + j];
            }
        }

        if (cnt) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int p = 0; p < cnt; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - p));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(buf + p), vl);
                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
                p += (int)vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            s_bl = __riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    /* top-left */
    {
        int cnt = 0;
        for (int i = top - 1; i > 0; i -= i & -i) {
            for (int j = left - 1; j > 0; j -= j & -j) {
                buf[cnt++] = tree[i * cols + j];
            }
        }

        if (cnt) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)cnt);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int p = 0; p < cnt; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cnt - p));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(buf + p), vl);
                vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
                p += (int)vl;
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            s_tl = __riscv_vmv_x_s_i32m1_i32(vred);
        }
    }

    return s_br - s_tr - s_bl + s_tl;
}
