/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2027
 * Dataset record id: teacher::codenet_4943dda86c31e9ed_variant_b::grounded_direct_v1
 * sample_id: codenet_4943dda86c31e9ed_variant_b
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
int refine_peak_blocks(const int *src, int rows, int cols, int radius, int *dst, unsigned char *mask) {
    if (!src || !dst || !mask || rows <= 0 || cols <= 0) return 0;
    if (radius < 1) radius = 1;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            mask[idx] = (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) ? 0u : 1u;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = row_base + c;
            if (!mask[idx]) continue;

            int v = src[idx];
            if (v <= src[idx - 1] || v <= src[idx + 1] || v <= src[idx - cols] || v <= src[idx + cols]) {
                mask[idx] = 0u;
                continue;
            }

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (rr == r && cc == c) continue;
                    mask[base + cc] = 0u;
                }
            }
        }
    }

    int active = 0;
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            if (!mask[idx]) {
                dst[idx] = 0;
                continue;
            }

            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long long sum = 0;
            int count = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int nidx = base + cc;
                    if (!mask[nidx]) continue;
                    sum += src[nidx];
                    ++count;
                }
            }

            dst[idx] = (count > 0) ? (int)(sum / count) : 0;
            ++active;
        }
    }

    return active;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_peak_blocks(const int *src, int rows, int cols, int radius, int *dst, unsigned char *mask)
{
    if (!src || !dst || !mask || rows <= 0 || cols <= 0) return 0;
    if (radius < 1) radius = 1;

    size_t total = (size_t)rows * (size_t)cols;
    int mask_i[total];

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(&mask_i[row_base + c], vz, vl);
                c += (int)vl;
            }
        } else {
            if (cols == 1) {
                mask_i[row_base] = 0;
            } else {
                mask_i[row_base] = 0;
                mask_i[row_base + cols - 1] = 0;
                for (int c = 1; c < cols - 1;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                    __riscv_vse32_v_i32m1(&mask_i[row_base + c], vone, vl);
                    c += (int)vl;
                }
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = row_base + c;
            if (!mask_i[idx]) continue;

            int v = src[idx];
            if (v <= src[idx - 1] || v <= src[idx + 1] || v <= src[idx - cols] || v <= src[idx + cols]) {
                mask_i[idx] = 0;
                continue;
            }

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int base = rr * cols;
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (rr == r && cc == c) continue;
                    mask_i[base + cc] = 0;
                }
            }
        }
    }

    for (size_t i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst + i, vz, vl);
        i += vl;
    }

    int active = 0;
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            if (!mask_i[idx]) {
                continue;
            }

            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int win_w = c1 - c0 + 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)win_w);
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols + c0;
                int rem = win_w;
                int off = 0;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + base + off, vl);
                    vint32m1_t vmaski = __riscv_vle32_v_i32m1(mask_i + base + off, vl);
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vmaski, 0, vl);

                    vcnt = __riscv_vadd_vx_i32m1_m(m, vcnt, 1, vl);
                    vint64m2_t vsrc64 = __riscv_vwadd_vx_i64m2(vsrc, 0, vl);
                    vsum = __riscv_vadd_vv_i64m2_m(m, vsum, vsrc64, vl);

                    off += (int)vl;
                    rem -= (int)vl;
                }
            }

            vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t rsum = __riscv_vredsum_vs_i64m2_i64m1(vsum, z64, vlmax);
            long sum = 0;
            __riscv_vse64_v_i64m1(&sum, rsum, 1);

            vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, 1);
            vint32m1_t rcnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt, z32, vlmax);
            int count = 0;
            __riscv_vse32_v_i32m1(&count, rcnt, 1);

            dst[idx] = (count > 0) ? (int)((long long)sum / count) : 0;
            ++active;
        }
    }

    for (size_t i = 0; i < total; ++i) {
        mask[i] = (unsigned char)(mask_i[i] ? 1u : 0u);
    }

    return active;
}
