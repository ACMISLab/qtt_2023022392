/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3128
 * Dataset record id: teacher::codenet_7623ac107228ad35_variant_b::grounded_direct_v1
 * sample_id: codenet_7623ac107228ad35_variant_b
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
void accumulate_prime_neighbors(const int *matrix, int rows, int cols, int limit, unsigned char *mark, int *out) {
    if (!matrix || !mark || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows * cols; ++i) {
        out[i] = 0;
    }

    if (limit < 2) {
        return;
    }

    for (int v = 0; v <= limit; ++v) {
        mark[v] = 0;
    }
    mark[0] = 1;
    mark[1] = 1;

    for (int v = 4; v <= limit; v += 2) {
        mark[v] = 1;
    }

    for (int p = 3; p <= limit / p; p += 2) {
        if (mark[p] == 0) {
            for (int m = p * p; m <= limit; m += (p << 1)) {
                mark[m] = 1;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int value = matrix[base + cc];
                    if (value >= 2 && value <= limit && mark[value] == 0) {
                        sum += value;
                    }
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighbors(const int *matrix, int rows, int cols, int limit, unsigned char *mark, int *out)
{
    if (!matrix || !mark || !out || rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = 0; idx < total;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - idx));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(out + idx, vz, vl);
        idx += (int)vl;
    }

    if (limit < 2) {
        return;
    }

    for (int v = 0; v <= limit; ++v) {
        mark[v] = 0;
    }
    mark[0] = 1;
    mark[1] = 1;

    for (int v = 4; v <= limit; v += 2) {
        mark[v] = 1;
    }

    for (int p = 3; p <= limit / p; p += 2) {
        if (mark[p] == 0) {
            for (int m = p * p; m <= limit; m += (p << 1)) {
                mark[m] = 1;
            }
        }
    }

    for (int i = 0; i < total; ++i) {
        int value = matrix[i];
        out[i] = (value >= 2 && value <= limit && mark[value] == 0) ? value : 0;
    }

    int hbuf0[cols];
    int hbuf1[cols];
    int hbuf2[cols];
    int *h_prev = hbuf0;
    int *h_cur = hbuf1;
    int *h_next = hbuf2;

    {
        const int *src = out;
        int *dst = h_cur;
        if (cols == 1) {
            dst[0] = src[0];
        } else {
            dst[0] = src[0] + src[1];
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));
                vint32m4_t vlft = __riscv_vle32_v_i32m4(src + c - 1, vl);
                vint32m4_t vmid = __riscv_vle32_v_i32m4(src + c, vl);
                vint32m4_t vrgt = __riscv_vle32_v_i32m4(src + c + 1, vl);
                vint32m4_t vsum = __riscv_vadd_vv_i32m4(vlft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m4(vsum, vrgt, vl);
                __riscv_vse32_v_i32m4(dst + c, vsum, vl);
                c += (int)vl;
            }
            dst[cols - 1] = src[cols - 2] + src[cols - 1];
        }
    }

    if (rows == 1) {
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(cols - c));
            vint32m8_t v = __riscv_vle32_v_i32m8(h_cur + c, vl);
            __riscv_vse32_v_i32m8(out + c, v, vl);
            c += (int)vl;
        }
        return;
    }

    {
        const int *src = out + cols;
        int *dst = h_next;
        if (cols == 1) {
            dst[0] = src[0];
        } else {
            dst[0] = src[0] + src[1];
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));
                vint32m4_t vlft = __riscv_vle32_v_i32m4(src + c - 1, vl);
                vint32m4_t vmid = __riscv_vle32_v_i32m4(src + c, vl);
                vint32m4_t vrgt = __riscv_vle32_v_i32m4(src + c + 1, vl);
                vint32m4_t vsum = __riscv_vadd_vv_i32m4(vlft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m4(vsum, vrgt, vl);
                __riscv_vse32_v_i32m4(dst + c, vsum, vl);
                c += (int)vl;
            }
            dst[cols - 1] = src[cols - 2] + src[cols - 1];
        }
    }

    {
        int c = 0;
        int *dst = out;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            vint32m4_t va = __riscv_vle32_v_i32m4(h_cur + c, vl);
            vint32m4_t vb = __riscv_vle32_v_i32m4(h_next + c, vl);
            vint32m4_t vs = __riscv_vadd_vv_i32m4(va, vb, vl);
            __riscv_vse32_v_i32m4(dst + c, vs, vl);
            c += (int)vl;
        }
    }

    if (rows == 2) {
        int c = 0;
        int *dst = out + cols;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            vint32m4_t va = __riscv_vle32_v_i32m4(h_cur + c, vl);
            vint32m4_t vb = __riscv_vle32_v_i32m4(h_next + c, vl);
            vint32m4_t vs = __riscv_vadd_vv_i32m4(va, vb, vl);
            __riscv_vse32_v_i32m4(dst + c, vs, vl);
            c += (int)vl;
        }
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int *tmp = h_prev;
        h_prev = h_cur;
        h_cur = h_next;
        h_next = tmp;

        {
            const int *src = out + (r + 1) * cols;
            int *dst = h_next;
            if (cols == 1) {
                dst[0] = src[0];
            } else {
                dst[0] = src[0] + src[1];
                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)((cols - 1) - c));
                    vint32m4_t vlft = __riscv_vle32_v_i32m4(src + c - 1, vl);
                    vint32m4_t vmid = __riscv_vle32_v_i32m4(src + c, vl);
                    vint32m4_t vrgt = __riscv_vle32_v_i32m4(src + c + 1, vl);
                    vint32m4_t vsum = __riscv_vadd_vv_i32m4(vlft, vmid, vl);
                    vsum = __riscv_vadd_vv_i32m4(vsum, vrgt, vl);
                    __riscv_vse32_v_i32m4(dst + c, vsum, vl);
                    c += (int)vl;
                }
                dst[cols - 1] = src[cols - 2] + src[cols - 1];
            }
        }

        {
            int c = 0;
            int *dst = out + r * cols;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vint32m4_t va = __riscv_vle32_v_i32m4(h_prev + c, vl);
                vint32m4_t vb = __riscv_vle32_v_i32m4(h_cur + c, vl);
                vint32m4_t vc = __riscv_vle32_v_i32m4(h_next + c, vl);
                vint32m4_t vs = __riscv_vadd_vv_i32m4(va, vb, vl);
                vs = __riscv_vadd_vv_i32m4(vs, vc, vl);
                __riscv_vse32_v_i32m4(dst + c, vs, vl);
                c += (int)vl;
            }
        }
    }

    {
        int c = 0;
        int *dst = out + (rows - 1) * cols;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            vint32m4_t va = __riscv_vle32_v_i32m4(h_cur + c, vl);
            vint32m4_t vb = __riscv_vle32_v_i32m4(h_next + c, vl);
            vint32m4_t vs = __riscv_vadd_vv_i32m4(va, vb, vl);
            __riscv_vse32_v_i32m4(dst + c, vs, vl);
            c += (int)vl;
        }
    }
}
