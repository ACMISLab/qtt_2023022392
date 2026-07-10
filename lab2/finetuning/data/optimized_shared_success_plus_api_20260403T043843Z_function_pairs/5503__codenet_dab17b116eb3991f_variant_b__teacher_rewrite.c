/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5503
 * Dataset record id: teacher::codenet_dab17b116eb3991f_variant_b::grounded_direct_v1
 * sample_id: codenet_dab17b116eb3991f_variant_b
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
int propagate_multiples_with_neighbors(int n, const int src[n][n], int dst[n][n]) {
    if (n <= 0) {
        return 0;
    }

    int updates = 0;

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            dst[r][c] = 0;
        }
    }

    for (int i = 2; i < n; ++i) {
        if (src[i][i] == 0) {
            continue;
        }

        int pivot = src[i][i];
        for (int r = i * 2; r < n; r += i) {
            for (int c = i * 2; c < n; c += i) {
                dst[r][c] += pivot + src[r][i] + src[i][c];
                ++updates;
            }
        }
    }

    for (int r = 1; r < n - 1; ++r) {
        for (int c = 1; c < n - 1; ++c) {
            int neighbor_sum = dst[r - 1][c] + dst[r + 1][c] + dst[r][c - 1] + dst[r][c + 1];
            dst[r][c] += neighbor_sum / 4;
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_multiples_with_neighbors(int n, const int src[n][n], int dst[n][n]) {
    if (n <= 0) {
        return 0;
    }

    int updates = 0;

    for (int r = 0; r < n; ++r) {
        int c = 0;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&dst[r][c], vzero, vl);
            c += (int)vl;
        }
    }

    for (int i = 2; i < n; ++i) {
        int pivot = src[i][i];
        if (pivot == 0) {
            continue;
        }

        int count = (n - 1) / i - 1;
        if (count <= 0) {
            continue;
        }
        updates += count * count;

        ptrdiff_t col_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        const int *src_i = src[i];
        for (int r = i * 2; r < n; r += i) {
            int base = pivot + src[r][i];
            int c = i * 2;
            while (c < n) {
                int remaining = ((n - 1) - c) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vdst = __riscv_vlse32_v_i32m1(&dst[r][c], col_stride, vl);
                vint32m1_t vsrc = __riscv_vlse32_v_i32m1(&src_i[c], col_stride, vl);
                vdst = __riscv_vadd_vv_i32m1(vdst, __riscv_vadd_vx_i32m1(vsrc, base, vl), vl);
                __riscv_vsse32_v_i32m1(&dst[r][c], col_stride, vdst, vl);
                c += (int)vl * i;
            }
        }
    }

    if (n > 2) {
        int *dst_flat = &dst[0][0];
        ptrdiff_t diag_stride = (ptrdiff_t)(n - 1) * (ptrdiff_t)sizeof(int);
        int last = n - 2;

        for (int d = 2; d <= 2 * last; ++d) {
            int r0 = 1;
            int r1 = last;
            int lo = d - last;
            if (lo > r0) {
                r0 = lo;
            }
            int hi = d - 1;
            if (hi < r1) {
                r1 = hi;
            }

            int len = r1 - r0 + 1;
            if (len <= 0) {
                continue;
            }

            int c0 = d - r0;
            int idx0 = r0 * n + c0;

            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                int *p = dst_flat + idx0 + off * (n - 1);

                vint32m1_t vcenter = __riscv_vlse32_v_i32m1(p, diag_stride, vl);
                vint32m1_t vn = __riscv_vlse32_v_i32m1(p - n, diag_stride, vl);
                vint32m1_t vs = __riscv_vlse32_v_i32m1(p + n, diag_stride, vl);
                vint32m1_t vw = __riscv_vlse32_v_i32m1(p - 1, diag_stride, vl);
                vint32m1_t ve = __riscv_vlse32_v_i32m1(p + 1, diag_stride, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vn, vs, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vw, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, ve, vl);

                vint32m1_t sign = __riscv_vsra_vx_i32m1(vsum, 31, vl);
                vint32m1_t bias = __riscv_vand_vx_i32m1(sign, 3, vl);
                vint32m1_t vq = __riscv_vsra_vx_i32m1(__riscv_vadd_vv_i32m1(vsum, bias, vl), 2, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vcenter, vq, vl);
                __riscv_vsse32_v_i32m1(p, diag_stride, vout, vl);

                off += (int)vl;
            }
        }
    }

    return updates;
}
