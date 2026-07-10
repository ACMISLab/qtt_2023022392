/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4072
 * Dataset record id: teacher::codenet_9d01ae31ba51f62b_variant_b::grounded_direct_v1
 * sample_id: codenet_9d01ae31ba51f62b_variant_b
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
int neighborhood_product_map(const int *matrix, int rows, int cols, int radius, int mod, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || radius < 0 || mod <= 1) {
        return -1;
    }

    int checksum = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long long res = 1;
            for (int i = r0; i <= r1; ++i) {
                int base = i * cols;
                for (int j = c0; j <= c1; ++j) {
                    int term = matrix[base + j] % mod;
                    if (term < 0) term += mod;
                    res = (res * term) % mod;
                }
            }

            out[r * cols + c] = (int)res;
            checksum += (int)res;
            checksum %= mod;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_product_map(const int *matrix, int rows, int cols, int radius, int mod, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || radius < 0 || mod <= 1) {
        return -1;
    }

    int checksum = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = c - radius;
            int c1 = c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            long long res = 1;
            const int width = c1 - c0 + 1;
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            const vuint64m2_t vid = __riscv_vid_v_u64m2(vlmax);

            for (int i = r0; i <= r1; ++i) {
                const int *row_ptr = matrix + (size_t)i * (size_t)cols + (size_t)c0;

                vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vlmax);
                int j = 0;
                while (j < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);

                    vint32m1_t vterm = __riscv_vrem_vx_i32m1(v, mod, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vterm, 0, vl);
                    vterm = __riscv_vadd_vx_i32m1_m(mneg, vterm, mod, vl);

                    vint64m2_t term64 = __riscv_vsext_vf2_i64m2(vterm, vl);
                    vprod = __riscv_vmul_vv_i64m2(vprod, term64, vl);
                    vprod = __riscv_vrem_vx_i64m2(vprod, (long)mod, vl);

                    j += (int)vl;
                }

                for (size_t off = 1; off < vlmax; off <<= 1) {
                    vbool32_t mm = __riscv_vmsltu_vx_u64m2_b32(vid, (uint64_t)(vlmax - off), vlmax);
                    vint64m2_t vshift = __riscv_vslidedown_vx_i64m2(vprod, off, vlmax);
                    vint64m2_t vmul = __riscv_vmul_vv_i64m2(vprod, vshift, vlmax);
                    vmul = __riscv_vrem_vx_i64m2(vmul, (long)mod, vlmax);
                    vprod = __riscv_vmerge_vvm_i64m2(vprod, vmul, mm, vlmax);
                }

                long long row_prod = (long long)__riscv_vmv_x_s_i64m2_i64(vprod);
                res = (res * row_prod) % mod;
            }

            out[(size_t)r * (size_t)cols + (size_t)c] = (int)res;
            checksum += (int)res;
            checksum %= mod;
        }
    }

    return checksum;
}
