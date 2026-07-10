/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0533
 * Dataset record id: teacher::codenet_11035a946f45d835_variant_b::grounded_direct_v1
 * sample_id: codenet_11035a946f45d835_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
int matrix_relax_until_stable(int rows, int cols, float grid[rows][cols], float scratch[rows][cols], int max_iter, float epsilon) {
    if (!grid || !scratch || rows <= 0 || cols <= 0 || max_iter <= 0) {
        return 0;
    }
    if (rows < 3 || cols < 3) {
        return 0;
    }

    float (*cur)[cols] = grid;
    float (*next)[cols] = scratch;
    float eps2 = epsilon * epsilon;
    int k = rows - 2;
    int iter = 0;

    while (iter < max_iter && k >= 1) {
        int last = -1;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                next[r][c] = cur[r][c];
            }
        }

        int r = 1;
        while (r <= k) {
            for (int c = 1; c < cols - 1; ++c) {
                float neighbor_sum = cur[r - 1][c] + cur[r + 1][c] + cur[r][c - 1] + cur[r][c + 1];
                float updated = 0.5f * cur[r][c] + 0.125f * neighbor_sum;
                next[r][c] = updated;

                float diff = updated - cur[r][c];
                if (diff * diff > eps2) {
                    last = r;
                }
            }
            ++r;
        }

        float (*tmp)[cols] = cur;
        cur = next;
        next = tmp;
        k = last;
        ++iter;
    }

    if (cur != grid) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                grid[r][c] = cur[r][c];
            }
        }
    }

    return iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_relax_until_stable(int rows, int cols, float grid[rows][cols], float scratch[rows][cols], int max_iter, float epsilon)
{
    if (!grid || !scratch || rows <= 0 || cols <= 0 || max_iter <= 0) {
        return 0;
    }
    if (rows < 3 || cols < 3) {
        return 0;
    }

    float (*cur)[cols] = grid;
    float (*next)[cols] = scratch;
    float eps2 = epsilon * epsilon;
    int k = rows - 2;
    int iter = 0;

    while (iter < max_iter && k >= 1) {
        int last = -1;

        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(&cur[r][c], vl);
                __riscv_vse32_v_f32m1(&next[r][c], v, vl);
                c += (int)vl;
            }
        }

        int r = 1;
        while (r <= k) {
            int row_changed = 0;
            int c = 1;

            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vfloat32m1_t vtop = __riscv_vle32_v_f32m1(&cur[r - 1][c], vl);
                vfloat32m1_t vbottom = __riscv_vle32_v_f32m1(&cur[r + 1][c], vl);
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&cur[r][c - 1], vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&cur[r][c + 1], vl);
                vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(&cur[r][c], vl);

                vfloat32m1_t vns = __riscv_vfadd_vv_f32m1(vtop, vbottom, vl);
                vns = __riscv_vfadd_vv_f32m1(vns, vleft, vl);
                vns = __riscv_vfadd_vv_f32m1(vns, vright, vl);

                vfloat32m1_t vcenter_scaled = __riscv_vfmul_vf_f32m1(vcenter, 0.5f, vl);
                vfloat32m1_t vns_scaled = __riscv_vfmul_vf_f32m1(vns, 0.125f, vl);
                vfloat32m1_t vupdated = __riscv_vfadd_vv_f32m1(vcenter_scaled, vns_scaled, vl);

                __riscv_vse32_v_f32m1(&next[r][c], vupdated, vl);

                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vupdated, vcenter, vl);
                vfloat32m1_t vdiff2 = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(vdiff2, eps2, vl);
                if (__riscv_vcpop_m_b32(m, vl) != 0) {
                    row_changed = 1;
                }

                c += (int)vl;
            }

            if (row_changed) {
                last = r;
            }
            ++r;
        }

        float (*tmp)[cols] = cur;
        cur = next;
        next = tmp;
        k = last;
        ++iter;
    }

    if (cur != grid) {
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(&cur[r][c], vl);
                __riscv_vse32_v_f32m1(&grid[r][c], v, vl);
                c += (int)vl;
            }
        }
    }

    return iter;
}
