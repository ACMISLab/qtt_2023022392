/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1527
 * Dataset record id: teacher::codenet_367c4933168102d9_variant_b::grounded_direct_v1
 * sample_id: codenet_367c4933168102d9_variant_b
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
void evaluate_grid_match(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b, int ret[2]) {
    ret[0] = 0;
    ret[1] = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int av = a[i * stride_a + j];
            int bv = b[i * stride_b + j];

            if (av == bv) {
                ret[0]++;
            } else {
                int near = 0;
                for (int di = -1; di <= 1 && !near; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                            continue;
                        }
                        if (av == b[ni * stride_b + nj]) {
                            near = 1;
                            break;
                        }
                    }
                }
                ret[1] += near;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void evaluate_grid_match(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b, int ret[2])
{
    int match = 0;
    int near_count = 0;

    ret[0] = 0;
    ret[1] = 0;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        const int32_t *a_row = (const int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)stride_a);
        const int32_t *b_row = (const int32_t *)(b + (ptrdiff_t)i * (ptrdiff_t)stride_b);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
        vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0u, vlmax);

        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t va = __riscv_vle32_v_i32m1(a_row + j, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(b_row + j, vl);

            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            vacc = __riscv_vadd_vx_u32m1_m(meq, vacc, 1u, vl);

            j += (int)vl;
        }

        vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, 1);
        vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero_u32, vlmax);
        match += (int)__riscv_vmv_x_s_u32m1_u32(vsum);

        for (int j2 = 0; j2 < cols; ++j2) {
            int av = a_row[j2];
            int bv = b_row[j2];
            if (av == bv) {
                continue;
            }

            int near = 0;
            for (int di = -1; di <= 1 && !near; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                const int32_t *b_nrow = (const int32_t *)(b + (ptrdiff_t)ni * (ptrdiff_t)stride_b);
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j2 + dj;
                    if ((di == 0 && dj == 0) || nj < 0 || nj >= cols) {
                        continue;
                    }
                    if (av == b_nrow[nj]) {
                        near = 1;
                        break;
                    }
                }
            }
            near_count += near;
        }
    }

    ret[0] = match;
    ret[1] = near_count;
}
