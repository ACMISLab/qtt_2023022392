/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1918
 * Dataset record id: teacher::codenet_44b1bdd7a9ffcdc5_variant_b::grounded_direct_v1
 * sample_id: codenet_44b1bdd7a9ffcdc5_variant_b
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
int gcd2x2_block_reduce(const int *grid, int rows, int cols, int *out) {
    if (grid == 0 || out == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    int r = 0;
    long long total = 0;

    while (r < rows - 1) {
        int c = 0;
        while (c < cols - 1) {
            int base = r * cols + c;
            unsigned int vals[4];

            vals[0] = (grid[base] < 0) ? (unsigned int)(-(long long)grid[base]) : (unsigned int)grid[base];
            vals[1] = (grid[base + 1] < 0) ? (unsigned int)(-(long long)grid[base + 1]) : (unsigned int)grid[base + 1];
            vals[2] = (grid[base + cols] < 0) ? (unsigned int)(-(long long)grid[base + cols]) : (unsigned int)grid[base + cols];
            vals[3] = (grid[base + cols + 1] < 0) ? (unsigned int)(-(long long)grid[base + cols + 1]) : (unsigned int)grid[base + cols + 1];

            unsigned int g = vals[0];
            int k = 1;

            while (k < 4) {
                unsigned int a = g;
                unsigned int b = vals[k];

                if (a < b) {
                    unsigned int t = a;
                    a = b;
                    b = t;
                }

                while (b != 0u) {
                    unsigned int t = a % b;
                    a = b;
                    b = t;
                }

                g = a;
                k++;
            }

            int mapped = (g > 2147483647u) ? 2147483647 : (int)g;
            out[r * (cols - 1) + c] = mapped;
            total += mapped;
            c++;
        }
        r++;
    }

    if (total > 2147483647LL) {
        return 2147483647;
    }
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gcd2x2_block_reduce(const int *grid, int rows, int cols, int *out)
{
    if (grid == 0 || out == 0 || rows < 2 || cols < 2) {
        return 0;
    }

    const int out_cols = cols - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)out_cols);
    vuint64m2_t vsum = __riscv_vmv_v_x_u64m2(0, vlmax);

    for (int r = 0; r < rows - 1; r++) {
        const unsigned int *row0 = (const unsigned int *)(grid + (ptrdiff_t)r * (ptrdiff_t)cols);
        const unsigned int *row1 = row0 + (ptrdiff_t)cols;
        unsigned int *out_row = (unsigned int *)(out + (ptrdiff_t)r * (ptrdiff_t)out_cols);

        int c = 0;
        while (c < out_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));

            vuint32m1_t v00 = __riscv_vle32_v_u32m1(row0 + c, vl);
            vuint32m1_t v01 = __riscv_vle32_v_u32m1(row0 + c + 1, vl);
            vuint32m1_t v10 = __riscv_vle32_v_u32m1(row1 + c, vl);
            vuint32m1_t v11 = __riscv_vle32_v_u32m1(row1 + c + 1, vl);

            vbool32_t n00 = __riscv_vmsgtu_vx_u32m1_b32(v00, 2147483647u, vl);
            vbool32_t n01 = __riscv_vmsgtu_vx_u32m1_b32(v01, 2147483647u, vl);
            vbool32_t n10 = __riscv_vmsgtu_vx_u32m1_b32(v10, 2147483647u, vl);
            vbool32_t n11 = __riscv_vmsgtu_vx_u32m1_b32(v11, 2147483647u, vl);

            vuint32m1_t v00a = __riscv_vrsub_vx_u32m1(v00, 0u, vl);
            vuint32m1_t v01a = __riscv_vrsub_vx_u32m1(v01, 0u, vl);
            vuint32m1_t v10a = __riscv_vrsub_vx_u32m1(v10, 0u, vl);
            vuint32m1_t v11a = __riscv_vrsub_vx_u32m1(v11, 0u, vl);

            v00 = __riscv_vmerge_vvm_u32m1(v00, v00a, n00, vl);
            v01 = __riscv_vmerge_vvm_u32m1(v01, v01a, n01, vl);
            v10 = __riscv_vmerge_vvm_u32m1(v10, v10a, n10, vl);
            v11 = __riscv_vmerge_vvm_u32m1(v11, v11a, n11, vl);

            vuint32m1_t a = v00;
            vuint32m1_t b = v01;
            vbool32_t active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vuint32m1_t t = __riscv_vremu_vv_u32m1(a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u32m1(b, t, active, vl);
                active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }

            b = v10;
            active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vuint32m1_t t = __riscv_vremu_vv_u32m1(a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u32m1(b, t, active, vl);
                active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }

            b = v11;
            active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vuint32m1_t t = __riscv_vremu_vv_u32m1(a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u32m1(b, t, active, vl);
                active = __riscv_vmsne_vx_u32m1_b32(b, 0u, vl);
            }

            vuint32m1_t vmax = __riscv_vmv_v_x_u32m1(2147483647u, vl);
            vuint32m1_t mapped_u = __riscv_vminu_vv_u32m1(a, vmax, vl);
            __riscv_vse32_v_u32m1(out_row + c, mapped_u, vl);

            vuint64m2_t mapped64 = __riscv_vwaddu_vx_u64m2(mapped_u, 0u, vl);
            vsum = __riscv_vadd_vv_u64m2(vsum, mapped64, vl);

            c += (int)vl;
        }
    }

    __riscv_vsetvl_e64m2(vlmax);
    vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(vsum, vinit, vlmax);
    uint64_t total = __riscv_vmv_x_s_u64m1_u64(vred);

    if (total > 2147483647ULL) {
        return 2147483647;
    }
    return (int)total;
}
